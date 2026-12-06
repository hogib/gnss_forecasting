"""Development scoring: logistic models, leave one training year out (train years only, never validation).

    uv run python -m gnss_forecasting.score --features data/features/features.npz --labels data/labels \
        --out runs/dev_loyo

Models (each: standardised features, L2 logistic regression, C=1):
  rivals  rate, n7, n30, bg30
  gnss    log1p of zH30, zH90, zU30, zU90; dil90 and shear90 (0 where undefined) and has_strain; sH7 and sU7
          (sub-daily scatter z, 0 where undefined) and has_scatter
  both    rivals + gnss
  deep    rivals + the encoder's cell features (deep/embed.py; 0 where undefined) and has_deep, only with --deep
All three are scored on the same cell-days: train issue days with a label and the four GNSS z features
defined. For held-out year Y the model is fitted on the other train years, without the issue days within
HORIZON_DAYS of Y (their 14-day windows would share events with Y).

Measures, on the out-of-fold scores of each target (y_main headline, y_all):
  auc                 ROC AUC over all scored cell-days (scores ranked within their held-out year first)
  recall@{1,5,10}%    share of positive cell-days among the top 1 / 5 / 10 % of the year's cell-days
  event_top{5,10}     share of events whose cell is in the top 5 / 10 % of the cells scored on the day before
  event_median_rank   median of that day-before rank (0 = top, 1 = bottom)
  fold_auc            AUC of each held-out year that has a positive among its scored cell-days
  folds               cell-days and positives of each year among the rows scored (per target)
  auc_years_with_positives   the pooled AUC without the rows of years that have no positive
The GNSS z features need about nine months of a station's history (BASE_MIN residual days ending BASE_GAP
days before the issue day, features.py), and most stations of the cube start in January 2009. In 2009 the
z features are defined in 77 to 90 cells a day until September, and none of the 2009 target events falls in
one of them: 2009 then has scored cell-days but no positive, hence no fold AUC (checked 2026-12-06).
Writes OUT/summary.json and prints it. Nothing here reads validation or test days.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import protocol as P
from .fetch_kenv import git_commit, sha256

Z = ["zH30", "zH90", "zU30", "zU90"]
STRAIN = ["dil90", "shear90"]
SCATTER = ["sH7", "sU7"]
RIVALS = ["rate", "n7", "n30", "bg30"]
MODELS = {"rivals": "rivals", "gnss": "gnss", "both": "both"}
YEARS = list(range(P.DEV_START.year, P.VAL_START.year))


def design(x: np.ndarray, names: list[str], model: str) -> np.ndarray:
    col = {n: x[:, names.index(n)] for n in names}
    rv = [col[n] for n in RIVALS]
    gn = [np.log1p(np.abs(col[n])) for n in Z]
    has = np.isfinite(col["dil90"]).astype(float)
    gn += [np.nan_to_num(col[n], nan=0.0) for n in STRAIN] + [has]
    gn += [np.nan_to_num(col[n], nan=0.0) for n in SCATTER] + [np.isfinite(col["sH7"]).astype(float)]
    if model == "deep":
        dn = [n for n in names if n.startswith("pc")]
        dp = [np.nan_to_num(col[n], nan=0.0) for n in dn] + [np.isfinite(col[dn[0]]).astype(float)]
        return np.stack(rv + dp, axis=1)
    cols = {"rivals": rv, "gnss": gn, "both": rv + gn}[model]
    return np.stack(cols, axis=1)


def year_rank(score: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Score -> its quantile within the held-out year (0 lowest, 1 highest)."""
    out = np.empty_like(score)
    for y in np.unique(years):
        m = years == y
        order = score[m].argsort().argsort()
        out[m] = order / max(m.sum() - 1, 1)
    return out


def recall_at(q: np.ndarray, y: np.ndarray, frac: float) -> float:
    alarm = q >= 1 - frac
    return float(y[alarm].sum() / max(y.sum(), 1))


def loyo_scores(D, yy, yrs, ddu) -> np.ndarray:
    """Out-of-fold decision scores, leaving one train year out with the HORIZON_DAYS purge (NaN if unscored)."""
    score = np.full(len(yy), np.nan)
    for y_out in YEARS:
        test = yrs == y_out
        lo, hi = dt.date(y_out, 1, 1), dt.date(y_out + 1, 1, 1)
        near = (ddu >= lo - dt.timedelta(days=P.HORIZON_DAYS)) & (ddu < hi + dt.timedelta(days=P.HORIZON_DAYS))
        train = ~test & ~near
        if yy[train].sum() == 0 or test.sum() == 0:
            continue
        sc = StandardScaler().fit(D[train])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(D[train]), yy[train])
        score[test] = lr.decision_function(sc.transform(D[test]))
    return score


def pooled_auc(score, yy, yrs) -> float:
    """AUC over the scored rows, scores ranked within their held-out year first."""
    m = np.isfinite(score)
    return float(roc_auc_score(yy[m], year_rank(score[m], yrs[m])))


def loyo_auc(D, yy, yrs, ddu) -> float:
    """Pooled out-of-fold AUC (scores ranked within their year), as in main."""
    return pooled_auc(loyo_scores(D, yy, yrs, ddu), yy, yrs)


def fold_table(yy, yrs) -> dict:
    """Cell-days and positives of each train year among the rows scored. A year with no positive has no fold
    AUC: its rows still enter the pooled AUC, as negatives only."""
    return {str(y): {"cell_days": int((yrs == y).sum()), "positives": int(yy[yrs == y].sum())} for y in YEARS}


def load_features(args):
    """(names, X) of the features file, with the --deep cell features appended when given."""
    f = np.load(args.features)
    names, x = list(f["names"]), f["X"]
    if getattr(args, "deep", None):
        d = np.load(args.deep)
        assert list(d["cells"]) == list(f["cells"]) and list(d["days"]) == list(f["days"])
        names, x = names + list(d["names"]), np.concatenate([x, d["X"]], axis=-1)
    return f, names, x


def shift_null(args) -> int:
    f, names, xall = load_features(args)
    lab = np.load(args.labels / "labels.npz")
    days = np.array([dt.date.fromisoformat(d) for d in lab["days"]])
    tr = np.where(lab["split"] == "train")[0]
    X0 = xall[:, tr].copy()
    dd = days[tr]
    yr = np.array([d.year for d in dd])
    C, Dt, nF = X0.shape
    gcols = [names.index(n) for n in Z + STRAIN + SCATTER + ["n_gnss"]] + \
        [j for j, n in enumerate(names) if n.startswith("pc")]
    null_models = ("gnss", "both") + (("deep",) if args.deep else ())
    y = lab["y_main"][:, tr].reshape(-1)
    day_idx = np.tile(np.arange(Dt), C)
    rng = np.random.default_rng(20261128)
    out = {"real": {}, "null": {m: [] for m in null_models}}
    for run in range(args.shift_null + 1):
        X = X0.copy()
        if run > 0:
            for c in range(C):
                X[c][:, gcols] = np.roll(X0[c][:, gcols], int(rng.integers(365, Dt - 365)), axis=0)
        flat = X.reshape(-1, nF)
        ok = np.all(np.isfinite(flat[:, [names.index(n) for n in Z + RIVALS]]), axis=1) & (y >= 0)
        yy, did = y[ok].astype(int), day_idx[ok]
        for model in null_models:
            a = loyo_auc(design(flat[ok], names, model), yy, yr[did], dd[did])
            if run == 0:
                out["real"][model] = round(a, 3)
            else:
                out["null"][model].append(round(a, 3))
        print(f"run {run}: " + (json.dumps(out["real"]) if run == 0 else
                                " ".join(f"{m} {out['null'][m][-1]}" for m in null_models)), flush=True)
    for model in null_models:
        v = np.array(out["null"][model])
        out[model + "_null_mean"] = round(float(v.mean()), 3)
        out[model + "_null_p95"] = round(float(np.quantile(v, 0.95)), 3)
        out[model + "_share_null_ge_real"] = round(float((v >= out["real"][model]).mean()), 3)
    args.out.mkdir(parents=True, exist_ok=True)
    out.update(tool="gnss_forecasting.score --shift-null", argv=sys.argv, commit=git_commit(), seed=20261128,
               note="cell-days scored differ slightly between runs: a shift moves where the GNSS features are defined")
    (args.out / "shift_null.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("null", "argv")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--out", type=Path, default=Path("runs/dev_loyo"))
    ap.add_argument("--deep", type=Path, help="cell features of the pretrained encoder (deep/embed.py)")
    ap.add_argument("--shift-null", type=int, default=0, metavar="N",
                    help="time-slide null instead: N runs, each shifting every cell's GNSS features circularly "
                         "in time by its own random offset of at least a year (rivals and labels unchanged); "
                         "reports the gnss and both models on y_main")
    args = ap.parse_args(argv)
    if args.shift_null:
        return shift_null(args)

    f, names, xall = load_features(args)
    lab = np.load(args.labels / "labels.npz")
    assert list(f["cells"]) == list(lab["cells"]) and list(f["days"]) == list(lab["days"])
    days = np.array([dt.date.fromisoformat(d) for d in lab["days"]])
    split = lab["split"]
    tr = np.where(split == "train")[0]
    X = xall[:, tr]                                                     # C x Dt x F
    dd = days[tr]
    yr = np.array([d.year for d in dd])
    C, Dt, nF = X.shape
    cell_idx = np.repeat(np.arange(C), Dt)
    day_idx = np.tile(np.arange(Dt), C)
    flat = X.reshape(-1, nF)
    ok = np.all(np.isfinite(flat[:, [names.index(n) for n in Z + RIVALS]]), axis=1)

    events = [r for r in csv.DictReader(open(args.labels / "events.csv")) if r["cell"]]
    cells = list(lab["cells"])
    summary = {"scored_cell_days": int(ok.sum()), "train_cell_days": int(C * Dt), "targets": {}}
    for target in ("y_main", "y_all"):
        y = lab[target][:, tr].reshape(-1)
        use = ok & (y >= 0)
        yy, yrs, cid, did = y[use].astype(int), yr[day_idx[use]], cell_idx[use], day_idx[use]
        folds = fold_table(yy, yrs)
        res = {"positives": int(yy.sum()), "cell_days": int(use.sum()), "folds": folds}
        with_pos = np.isin(yrs, [int(y) for y, f in folds.items() if f["positives"] > 0])
        for model in list(MODELS) + (["deep"] if args.deep else []):
            D = design(flat[use], names, model)
            score = loyo_scores(D, yy, yrs, dd[did])
            fold_auc = {}
            for y_out in YEARS:
                test = (yrs == y_out) & np.isfinite(score)
                if 0 < yy[test].sum() < test.sum():
                    fold_auc[str(y_out)] = round(float(roc_auc_score(yy[test], score[test])), 3)
            m = np.isfinite(score)
            q = year_rank(score[m], yrs[m])
            ym = yy[m]
            r = {"auc": round(float(roc_auc_score(ym, q)), 3), "fold_auc": fold_auc,
                 "auc_years_with_positives": round(pooled_auc(np.where(with_pos, score, np.nan), yy, yrs), 3)}
            for frac in (0.01, 0.05, 0.10):
                r[f"recall@{int(frac * 100)}%"] = round(recall_at(q, ym, frac), 3)
            # event level: rank of the event's cell among cells scored on the day before the event
            grid = np.full((C, Dt), np.nan)
            grid[cid[m], did[m]] = score[m]
            ranks = []
            for e in events:
                if target == "y_main" and e["mainshock"] != "1":
                    continue
                ed = dt.date.fromisoformat(e["time"][:10]) - dt.timedelta(days=1)
                if ed not in set(dd) or split[np.where(days == ed)[0][0]] != "train":
                    continue
                j = int(np.where(dd == ed)[0][0])
                col = grid[:, j]
                i = cells.index(e["cell"])
                if not np.isfinite(col[i]):
                    continue
                v = col[np.isfinite(col)]
                ranks.append(float((v > col[i]).sum() / max(len(v) - 1, 1)))
            ranks = np.array(ranks)
            r["events_scored"] = int(len(ranks))
            r["event_top5"] = round(float((ranks <= 0.05).mean()), 3) if len(ranks) else None
            r["event_top10"] = round(float((ranks <= 0.10).mean()), 3) if len(ranks) else None
            r["event_median_rank"] = round(float(np.median(ranks)), 3) if len(ranks) else None
            res[model] = r
        summary["targets"][target] = res
    args.out.mkdir(parents=True, exist_ok=True)
    summary.update(tool="gnss_forecasting.score", argv=sys.argv, commit=git_commit(),
                   versions={"python": platform.python_version(), "numpy": np.__version__},
                   inputs={str(args.features): sha256(args.features), "labels.npz": sha256(args.labels / "labels.npz")},
                   written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["targets"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
