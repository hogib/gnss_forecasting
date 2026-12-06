"""An ETAS rival for the M >= 5 question, scored leave-one-year-out on the train years with time-slide nulls.

    uv run python -u -m gnss_forecasting.etas_rival --etas data/etas_labels/m35_mask --null-runs 200 \
        --workers 6 --out runs/etas_rival/v2

ETAS features of cell c on issue day d, from the vendored ETAS labels (etas_forecasting, AFAD M >= 3.5,
fitted on 2009-2013; data/etas_labels/m35_mask/PROVENANCE.md). The labels give, per cell and day, the integral
of the fitted intensity over the day (the compensator) from the actual history including events earlier the
same day, split into its background and triggered parts. Only day d itself is used, so the features use events
up to the end of day d, as every other feature does; the mask of the labels is not used.
  etas_trig   log10(triggered expectation on day d + TRIG_FLOOR)
  etas_bg     log10(background expectation per day; constant in time in this fit)
Two things are not out of fold. The ETAS parameters were fitted on all five train years, so the held-out year
helped fit them; this touches etas_trig through a handful of numbers. The background is a smoothed density of
the fit's events, the held-out year, later years and the M >= 5 targets themselves included (a mainshock is
mostly background), so etas_bg knows where the events of the whole period lie. Models with etas_bg are
therefore an upper bound for ETAS, not a fair rival; the models with etas_trig alone are the fair ones (added
on 2026-12-06 after run v1, which had only the etas_bg models, showed ETAS far above the rivals).

Models (logistic, as score.py; the rivals and GNSS designs are score.design's):
  rivals, both (rivals + GNSS)
  etas_trig, rivals_etas_trig, rivals_etas_trig_gnss          fair: the triggered term only
  etas, rivals_etas, rivals_etas_gnss                         with etas_bg: an upper bound
Rows: train issue days with a label, cells in both grids (446), and
  gnss rows  the four GNSS z and the rivals defined, as score.py (all models);
  all rows   the rivals defined, GNSS not required (the models without GNSS), which keeps 2009.
Measure: pooled AUC with scores ranked within their held-out year, fold AUCs, as score.py; y_main (headline) and
y_all.

Nulls, y_main, gnss rows, NULL_RUNS runs with seeds (SEED, run):
  GNSS shift: every cell's GNSS columns shifted circularly over the train issue days by its own offset of at
      least a year (score.py's null). Scored on the rows of the shifted data: X_gnss and X for X in
      rivals_etas_trig, rivals_etas; their difference against the real difference (does GNSS add to X?).
      The shift moves where the z features are defined, hence which rows and positives are scored; the
      difference is taken on the same rows, the plain AUC is not.
  ETAS shift: every cell's etas_trig shifted the same way (etas_bg is constant). Scored: etas_trig,
      rivals_etas_trig, etas, rivals_etas; rivals_etas_trig and rivals_etas minus the real rivals against the
      real differences (do ETAS's dynamics add to the rivals?).
Each is reported with the null mean, 95th percentile and the share of nulls at or above the real value.

Reads nothing from the validation or test years: the ETAS labels must end before protocol.VAL_START. Writes
OUT/summary.json with the provenance (argv, parameters, commit, versions, input hashes) into OUT.tmp and renames
it to OUT at the end; refuses an existing OUT. Exits nonzero when no positive is scored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import protocol as P
from .fetch_kenv import git_commit, sha256
from .score import RIVALS, SCATTER, STRAIN, YEARS, Z, design, fold_table, loyo_scores, pooled_auc

TRIG_FLOOR = 1e-6
ETAS_NAMES = ["etas_trig", "etas_bg"]
MODELS = ("rivals", "both", "etas_trig", "rivals_etas_trig", "rivals_etas_trig_gnss", "etas", "rivals_etas",
          "rivals_etas_gnss")
ALL_ROW_MODELS = ("rivals", "etas_trig", "rivals_etas_trig", "etas", "rivals_etas")
BASES = ("rivals_etas_trig", "rivals_etas")                        # GNSS is added to each under the GNSS shift
ETAS_SHIFTED = ("etas_trig", "rivals_etas_trig", "etas", "rivals_etas")
SEED = 20261206
MIN_SHIFT = 365


def etas_features(etas, cells: list[str], issue_days: list[dt.date]) -> np.ndarray:
    """(cells, issue days, 2): etas_trig and etas_bg of day d; NaN for cells outside the ETAS grid."""
    e_days = [dt.date.fromisoformat(s) for s in etas["days"]]
    if e_days[-1] >= P.VAL_START:
        raise ValueError("ETAS labels reach the validation years: use the train-year labels")
    j = np.array([(d - e_days[0]).days for d in issue_days])
    if j.min() < 0 or j.max() >= len(e_days):
        raise ValueError("issue days outside the ETAS days")
    index = {c: k for k, c in enumerate(etas["cells"])}
    out = np.full((len(cells), len(issue_days), 2), np.nan, dtype=np.float64)
    for i, c in enumerate(cells):
        k = index.get(c)
        if k is None:
            continue
        bg = np.asarray(etas["expected_background"][k], dtype=np.float64)
        trig = np.asarray(etas["expected"][k], dtype=np.float64) - bg
        out[i, :, 0] = np.log10(np.clip(trig[j], 0, None) + TRIG_FLOOR)
        out[i, :, 1] = np.log10(bg[j])
    return out


def model_design(flat: np.ndarray, names: list[str], model: str) -> np.ndarray:
    """score.design plus the ETAS columns (named in names): etas_trig only for the *etas_trig* models."""
    if "etas" not in model:
        return design(flat, names, model)
    et = flat[:, [names.index(n) for n in (["etas_trig"] if "etas_trig" in model else ETAS_NAMES)]]
    if not model.startswith("rivals"):
        return et
    return np.concatenate([design(flat, names, "both" if model.endswith("_gnss") else "rivals"), et], axis=1)


def shift_cells(x: np.ndarray, cols: list[int], rng: np.random.Generator) -> np.ndarray:
    """Copy of x (cells, days, features) with the given columns of every cell rolled by its own offset of at
    least MIN_SHIFT days (and at most n_days - MIN_SHIFT)."""
    out = x.copy()
    n = x.shape[1]
    for c in range(x.shape[0]):
        out[c][:, cols] = np.roll(x[c][:, cols], int(rng.integers(MIN_SHIFT, n - MIN_SHIFT)), axis=0)
    return out


def rows(x: np.ndarray, y: np.ndarray, names: list[str], need_gnss: bool):
    """Flattened rows with a label and the required features: (flat, y, day index)."""
    need = (Z if need_gnss else []) + RIVALS + ETAS_NAMES
    ok = np.all(np.isfinite(x[..., [names.index(n) for n in need]]), axis=-1) & (y >= 0)
    ci, di = np.nonzero(ok)
    return x[ci, di], y[ci, di].astype(int), di


def evaluate(x, y, names, dd, models, need_gnss=True) -> dict:
    """{model: {auc, fold_auc}} plus the fold table, leaving one train year out."""
    flat, yy, di = rows(x, y, names, need_gnss)
    yrs = np.array([d.year for d in dd])[di]
    ddu = dd[di]
    out = {"cell_days": int(len(yy)), "positives": int(yy.sum()), "folds": fold_table(yy, yrs)}
    for m in models:
        s = loyo_scores(model_design(flat, names, m), yy, yrs, ddu)
        fold = {}
        for y_out in YEARS:
            t = (yrs == y_out) & np.isfinite(s)
            if 0 < yy[t].sum() < t.sum():
                fold[str(y_out)] = round(float(roc_auc_score(yy[t], s[t])), 3)
        out[m] = {"auc": round(pooled_auc(s, yy, yrs), 4), "fold_auc": fold}
    return out


_DATA: dict = {}


def _null_run(run: int) -> dict:
    """One run of both nulls; the data are inherited from the parent (fork)."""
    x, y, names, dd, gcols, ecol = (_DATA[k] for k in ("x", "y", "names", "dd", "gcols", "ecol"))
    rng = np.random.default_rng([SEED, run])
    xg = shift_cells(x, gcols, rng)
    xe = shift_cells(x, [ecol], rng)
    gm = [m for b in BASES for m in (b, b + "_gnss")]
    g = evaluate(xg, y, names, dd, gm)
    e = evaluate(xe, y, names, dd, ETAS_SHIFTED)
    return {"run": run, "gnss_shift": {m: g[m]["auc"] for m in gm}, "etas_shift": {m: e[m]["auc"] for m in ETAS_SHIFTED}}


def null_stats(null: list[float], real: float) -> dict:
    v = np.array(null)
    return {"real": round(real, 4), "null_mean": round(float(v.mean()), 4),
            "null_p95": round(float(np.quantile(v, 0.95)), 4),
            "share_null_ge_real": round(float((v >= real).mean()), 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--etas", type=Path, default=Path("data/etas_labels/m35_mask"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--null-runs", type=int, default=P.NULL_RUNS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--log", type=Path, help="line-buffered log (default OUT.log)")
    args = ap.parse_args(argv)
    if args.out.exists():
        print(f"{args.out} exists: not overwritten", file=sys.stderr)
        return 2
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=False)
    logf = open(args.log or args.out.with_name(args.out.name + ".log"), "a", buffering=1)

    def log(msg):
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    log(f"start argv={sys.argv}")
    f = np.load(args.features)
    lab = np.load(args.labels / "labels.npz")
    assert list(f["cells"]) == list(lab["cells"]) and list(f["days"]) == list(lab["days"])
    etas = np.load(args.etas / "labels.npz")
    days = np.array([dt.date.fromisoformat(d) for d in lab["days"]])
    tr = np.where(lab["split"] == "train")[0]
    dd = days[tr]
    cells = [c for c in lab["cells"] if c in set(etas["cells"])]
    ci = np.array([list(lab["cells"]).index(c) for c in cells])
    ef = etas_features(etas, cells, list(dd))
    names = list(f["names"]) + ETAS_NAMES
    x = np.concatenate([f["X"][ci][:, tr].astype(np.float64), ef], axis=-1)
    log(f"{len(cells)} cells in both grids, {len(dd)} train issue days ({dd[0]} .. {dd[-1]})")

    summary = {"cells": len(cells), "issue_days": len(dd), "real": {}}
    t0 = time.time()
    for target in ("y_main", "y_all"):
        y = lab[target][ci][:, tr]
        summary["real"][target] = {"gnss_rows": evaluate(x, y, names, dd, MODELS),
                                   "all_rows": evaluate(x, y, names, dd, ALL_ROW_MODELS, need_gnss=False)}
        log(f"{target}: " + json.dumps({k: {m: v[m]["auc"] for m in v if isinstance(v[m], dict) and "auc" in v[m]}
                                        for k, v in summary["real"][target].items()}))
    log(f"real scores in {time.time() - t0:.0f} s")
    real = summary["real"]["y_main"]["gnss_rows"]
    if real["positives"] == 0:
        log("no positive scored")
        return 1

    nulls = []
    if args.null_runs:
        _DATA.update(x=x, y=lab["y_main"][ci][:, tr], names=names, dd=dd,
                     gcols=[names.index(n) for n in Z + STRAIN + SCATTER + ["n_gnss"]],
                     ecol=names.index("etas_trig"))
        t0 = time.time()
        ex = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) if args.workers > 1 else None
        results = ex.map(_null_run, range(1, args.null_runs + 1)) if ex else map(_null_run, range(1, args.null_runs + 1))
        for k, r in enumerate(results, 1):
            nulls.append(r)
            el = time.time() - t0
            log(f"null {k}/{args.null_runs}: gnss shift {json.dumps(r['gnss_shift'])} etas shift "
                f"{json.dumps(r['etas_shift'])} {el / k:.1f} s/run ETA {el / k * (args.null_runs - k) / 60:.1f} min")
        if ex:
            ex.shutdown()
        gs, es = {}, {}
        for b in BASES:
            g = b + "_gnss"
            gs[g] = null_stats([r["gnss_shift"][g] for r in nulls], real[g]["auc"])
            gs[g + "_minus_" + b] = null_stats([r["gnss_shift"][g] - r["gnss_shift"][b] for r in nulls],
                                               real[g]["auc"] - real[b]["auc"])
        for m in ETAS_SHIFTED:
            es[m] = null_stats([r["etas_shift"][m] for r in nulls], real[m]["auc"])
        for b in BASES:
            es[b + "_minus_rivals"] = null_stats([r["etas_shift"][b] - real["rivals"]["auc"] for r in nulls],
                                                 real[b]["auc"] - real["rivals"]["auc"])
        summary["nulls"] = {"gnss_shift": gs, "etas_shift": es, "runs": nulls}
    summary.update(tool="gnss_forecasting.etas_rival", argv=sys.argv, commit=git_commit(),
                   parameters={"trig_floor": TRIG_FLOOR, "seed": SEED, "min_shift_days": MIN_SHIFT,
                               "null_runs": args.null_runs, "workers": args.workers},
                   versions={"python": platform.python_version(), "numpy": np.__version__,
                             "sklearn": __import__("sklearn").__version__},
                   inputs={str(args.features): sha256(args.features),
                           "labels.npz": sha256(args.labels / "labels.npz"),
                           str(args.etas / "labels.npz"): sha256(args.etas / "labels.npz")},
                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    (tmp / "summary.json").write_text(json.dumps(summary, indent=1))
    tmp.rename(args.out)
    log(f"done: {args.out}/summary.json")
    if "nulls" in summary:
        log(json.dumps({k: {m: {kk: vv for kk, vv in s.items()} for m, s in v.items()}
                        for k, v in summary["nulls"].items() if k != "runs"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
