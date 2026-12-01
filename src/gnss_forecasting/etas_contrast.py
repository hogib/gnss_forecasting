"""Do the features say which cells get the M >= 3.5 events that ETAS leaves unexplained? Train years only.

    uv run python -m gnss_forecasting.etas_contrast --features data/features/features.npz \
        --labels data/labels --etas data/etas_labels/m35_mask --out runs/etas_contrast
    uv run python -m gnss_forecasting.etas_contrast ... --shift-null 100 --out runs/etas_contrast_null

Labels come from the repository etas_forecasting (vendored in data/etas_labels, see PROVENANCE.md there):
observed and ETAS-expected counts of AFAD events of magnitude 3.5 or more per 0.5 degree cell and day,
2009-2013, with cell-days masked for a year within 50 km of events of magnitude 5.0 or more.

For a train issue day d (protocol.split_of) the window is d+1 .. d+14, as for the M >= 5 question. Per cell,
O and E are the sums over the kept cell-days of the window. The cells of a window are those of the ETAS box
(26-45 E, 36-42 N) with the GNSS z and rival features defined on day d (as in score.py) and E > 0.

Model. Given the window's total N_d over its cells, the counts are multinomial with shares
softmax_c(log E_cd + f_cd), f = D beta with D the standardised design of score.py (rivals, gnss, both) and
an L2 penalty of 0.5 |beta|^2. f = 0 is ETAS. The score is the out-of-fold conditional log-likelihood gain
over ETAS per event-window, sum O (log p_model - log p_ETAS) / sum N, leaving one train year out and dropping
from the fit the issue days within HORIZON_DAYS of that year, as score.py does.

Any factor common to all cells of a window (the AFAD magnitude changes) cancels from the shares. ETAS itself
was fitted on all five train years; it is the offset, not part of what is learned. Without --validation
nothing here reads validation or test days.

Validation (--validation; the user's go of 2026-12-01; procedure written that day before it was run).

    uv run python -m gnss_forecasting.etas_contrast --validation --etas data/etas_labels/m35_mask_2009_2015 \
        --out runs/etas_contrast_val

The labels of 2014-2015 are the train-year ETAS fit run forward (nothing refitted). Each model is fitted once
on all train issue days, with the standardisation of the train rows, and scored on the validation issue days:
gain over ETAS per event-window, overall and per year. Judged: rivals + GNSS against rivals. It passes when
the gain of `both` minus the gain of `rivals` is positive and above the 95th percentile of protocol.NULL_RUNS
time-slide nulls; each null shifts every cell's GNSS features circularly over the development issue days
(train and validation) by its own random offset of at least a year, refits on train and scores validation.
Reported, not judged: GNSS alone, the rivals alone. It is scored once: an existing validation.json is never
overwritten. This is not the primary comparison of protocol.py (M >= 5, ROC AUC), which stays unscored; it
does read validation-year GNSS features against validation-year M >= 3.5 outcomes before that score exists.
Nothing reads the test years.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import protocol as P
from .fetch_kenv import git_commit, sha256
from .score import RIVALS, SCATTER, STRAIN, YEARS, Z, design

MODELS = ("rivals", "gnss", "both")
PENALTY = 1.0


def window_counts(etas, issue_days: list[dt.date]):
    """O and E (cells x issue days) over the kept cell-days of each window d+1 .. d+14."""
    e_days = [dt.date.fromisoformat(s) for s in etas["days"]]
    d0 = e_days[0]
    keep = etas["keep"]
    O = np.where(keep, etas["observed"], 0).astype(float)
    E = np.where(keep, etas["expected"], 0.0).astype(float)
    cO = np.concatenate([np.zeros((len(O), 1)), np.cumsum(O, axis=1)], axis=1)
    cE = np.concatenate([np.zeros((len(E), 1)), np.cumsum(E, axis=1)], axis=1)
    j = np.array([(d - d0).days for d in issue_days])
    assert j.min() >= -1 and j.max() + P.HORIZON_DAYS < len(e_days), "windows outside the ETAS days"
    lo, hi = j + 1, j + 1 + P.HORIZON_DAYS
    return cO[:, hi] - cO[:, lo], cE[:, hi] - cE[:, lo]


class Groups:
    """Rows (cell-windows) sorted by window, with the window's start offsets for segment sums."""

    def __init__(self, gid: np.ndarray):
        assert np.all(np.diff(gid) >= 0)
        self.gid = gid
        self.start = np.r_[0, np.nonzero(np.diff(gid))[0] + 1]

    def lse(self, eta):
        m = np.maximum.reduceat(eta, self.start)
        return m + np.log(np.add.reduceat(np.exp(eta - self.expand(m)), self.start))

    def expand(self, v):
        return np.repeat(v, np.diff(np.r_[self.start, len(self.gid)]))


def log_shares(off, D, beta, g: Groups):
    eta = off + (D @ beta if D is not None else 0.0)
    return eta - g.expand(g.lse(eta))


def fit(off, D, O, g: Groups):
    """beta maximising the conditional log-likelihood minus 0.5 PENALTY |beta|^2."""
    N = np.add.reduceat(O, g.start)

    def f(beta):
        lp = log_shares(off, D, beta, g)
        p = np.exp(lp)
        val = -np.sum(O * lp) + 0.5 * PENALTY * beta @ beta
        grad = -(D.T @ (O - g.expand(N) * p)) + PENALTY * beta
        return val, grad

    res = minimize(f, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "gtol": 1e-8})
    return res.x, bool(res.success)


def loyo_gain(D, O, off, gid, yr, dd):
    """Out-of-fold gain over ETAS per event-window, overall and per held-out year."""
    num, den, fold = 0.0, 0.0, {}
    ddu = dd[gid]
    for y_out in YEARS:
        test = yr[gid] == y_out
        lo, hi = dt.date(y_out, 1, 1), dt.date(y_out + 1, 1, 1)
        near = (ddu >= lo - dt.timedelta(days=P.HORIZON_DAYS)) & (ddu < hi + dt.timedelta(days=P.HORIZON_DAYS))
        train = ~test & ~near
        if not test.any() or O[train].sum() == 0:
            continue
        mu, sd = D[train].mean(0), D[train].std(0)
        sd[sd == 0] = 1.0
        Ds = (D - mu) / sd
        gtr, gte = Groups(gid[train]), Groups(gid[test])
        beta, _ = fit(off[train], Ds[train], O[train], gtr)
        lp_m = log_shares(off[test], Ds[test], beta, gte)
        lp_0 = log_shares(off[test], None, None, gte)
        n = O[test].sum()
        gain = float(np.sum(O[test] * (lp_m - lp_0)))
        fold[str(y_out)] = round(gain / n, 4) if n else None
        num, den = num + gain, den + n
    return num / den, fold


def prepare(X, names, O, E):
    """Rows of cell-windows with features defined and E > 0, sorted by window."""
    ok = np.all(np.isfinite(X[..., [names.index(n) for n in Z + RIVALS]]), axis=-1) & (E > 0)
    cid, did = np.nonzero(ok.T)[1], np.nonzero(ok.T)[0]               # sorted by day, then cell
    flat = X[cid, did]
    return flat, O[cid, did], np.log(E[cid, did]), did, cid


def split_gain(flat, names, O, off, did, is_val_day, years, models=MODELS):
    """Each model fitted on the train rows and scored on the validation rows.

    Args:
        flat, O, off, did: Rows of cell-windows from prepare (sorted by issue day index did).
        is_val_day: Per issue day, True for validation.
        years: Per issue day, its calendar year.

    Returns:
        {model: {gain_per_event, by_year, events, converged}}.
    """
    te = is_val_day[did]
    tr = ~te
    gtr, gte = Groups(did[tr]), Groups(did[te])
    lp_0 = log_shares(off[te], None, None, gte)
    yr = years[did[te]]
    out = {}
    for model in models:
        D = design(flat, names, model)
        mu, sd = D[tr].mean(0), D[tr].std(0)
        sd[sd == 0] = 1.0
        Ds = (D - mu) / sd
        beta, ok = fit(off[tr], Ds[tr], O[tr], gtr)
        g = O[te] * (log_shares(off[te], Ds[te], beta, gte) - lp_0)
        n = O[te].sum()
        out[model] = {"gain_per_event": float(g.sum() / n), "events": float(n), "converged": ok,
                      "by_year": {str(int(y)): float(g[yr == y].sum() / max(O[te][yr == y].sum(), 1))
                                  for y in np.unique(yr)}}
    return out


def validation(args) -> int:
    name = "validation.json"
    if (args.out / name).exists():
        print(f"{args.out / name} exists: validation is scored once", file=sys.stderr)
        return 1
    f = np.load(args.features)
    names, xall = list(f["names"]), f["X"]
    lab = np.load(args.labels / "labels.npz")
    assert list(f["cells"]) == list(lab["cells"]) and list(f["days"]) == list(lab["days"])
    days = np.array([dt.date.fromisoformat(d) for d in lab["days"]])
    dev = np.where((lab["split"] == "train") | (lab["split"] == "val"))[0]
    dd = days[dev]
    assert dd.max() + dt.timedelta(days=P.HORIZON_DAYS + 1) <= P.TEST_START, "a window reaches the test years"
    is_val = lab["split"][dev] == "val"
    years = np.array([d.year for d in dd])

    etas = np.load(args.etas / "labels.npz")
    e_cells, g_cells = list(etas["cells"]), list(f["cells"])
    both_cells = [c for c in g_cells if c in e_cells]
    gi = np.array([g_cells.index(c) for c in both_cells])
    ei = np.array([e_cells.index(c) for c in both_cells])
    X0 = xall[gi][:, dev]
    Ow, Ew = window_counts({k: etas[k][ei] if etas[k].ndim == 2 and k != "days" else etas[k]
                            for k in etas.files}, list(dd))
    C, Dd, _ = X0.shape
    print(f"{C} cells; {int((~is_val).sum())} train and {int(is_val.sum())} validation issue days; "
          f"{int(Ow[:, ~is_val].sum())} train and {int(Ow[:, is_val].sum())} validation event-windows over "
          f"kept cell-days; {args.null_runs} null runs", flush=True)

    gcols = [names.index(n) for n in Z + STRAIN + SCATTER + ["n_gnss"]]
    rng = np.random.default_rng(20261201)
    out = {"cells": C, "train_issue_days": int((~is_val).sum()), "val_issue_days": int(is_val.sum()),
           "null": {m: [] for m in ("gnss", "both")}}
    t0 = time.time()
    for run in range(args.null_runs + 1):
        X = X0
        if run > 0:
            X = X0.copy()
            for c in range(C):
                X[c][:, gcols] = np.roll(X0[c][:, gcols], int(rng.integers(365, Dd - 365)), axis=0)
        flat, O, off, did, _ = prepare(X, names, Ow, Ew)
        res = split_gain(flat, names, O, off, did, is_val, years, MODELS if run == 0 else ("gnss", "both"))
        if run == 0:
            out["models"] = res
            out["rows_train"], out["rows_val"] = int((~is_val[did]).sum()), int(is_val[did].sum())
            print(json.dumps(res, indent=1), flush=True)
        else:
            for m in ("gnss", "both"):
                out["null"][m].append(res[m]["gain_per_event"])
            el = time.time() - t0
            print(f"null run {run}/{args.null_runs}: " + " ".join(f"{m} {res[m]['gain_per_event']:+.4f}"
                                                                  for m in ("gnss", "both"))
                  + f"  {el / (run + 1):.1f} s/run  ETA {el / (run + 1) * (args.null_runs - run):.0f} s", flush=True)
    riv = out["models"]["rivals"]["gain_per_event"]
    out["both_minus_rivals"] = out["models"]["both"]["gain_per_event"] - riv
    if args.null_runs:
        diff = np.array(out["null"]["both"]) - riv
        out["both_minus_rivals_null_mean"] = float(diff.mean())
        out["both_minus_rivals_null_p95"] = float(np.quantile(diff, 0.95))
        out["share_null_ge_real"] = float((diff >= out["both_minus_rivals"]).mean())
        out["gnss_null_p95"] = float(np.quantile(out["null"]["gnss"], 0.95))
        out["passes"] = bool(out["both_minus_rivals"] > 0
                             and out["both_minus_rivals"] > out["both_minus_rivals_null_p95"])
    args.out.mkdir(parents=True, exist_ok=True)
    out.update(tool="gnss_forecasting.etas_contrast --validation", argv=sys.argv, commit=git_commit(),
               seed=20261201, penalty=PENALTY, null_runs=args.null_runs,
               versions={"python": platform.python_version(), "numpy": np.__version__},
               inputs={str(args.features): sha256(args.features),
                       "labels.npz": sha256(args.labels / "labels.npz"),
                       "etas labels.npz": sha256(args.etas / "labels.npz")},
               written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    tmp = args.out / (name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(args.out / name)
    if out["models"]["rivals"]["events"] == 0:
        print("no events in any validation window", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in out.items() if k not in ("null", "argv", "models")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--etas", type=Path, default=Path("data/etas_labels/m35_mask"))
    ap.add_argument("--out", type=Path, default=Path("runs/etas_contrast"))
    ap.add_argument("--shift-null", type=int, default=0, metavar="N",
                    help="N time-slide runs: every cell's GNSS features shifted circularly over the train issue "
                         "days by its own random offset of at least a year (rivals and labels unchanged)")
    ap.add_argument("--validation", action="store_true",
                    help="fit on the train issue days and score the validation ones once (see the docstring)")
    ap.add_argument("--null-runs", type=int, default=P.NULL_RUNS, help="time-slide nulls of --validation")
    args = ap.parse_args(argv)
    if args.validation:
        return validation(args)

    f = np.load(args.features)
    names, xall = list(f["names"]), f["X"]
    lab = np.load(args.labels / "labels.npz")
    assert list(f["cells"]) == list(lab["cells"]) and list(f["days"]) == list(lab["days"])
    days = np.array([dt.date.fromisoformat(d) for d in lab["days"]])
    tr = np.where(lab["split"] == "train")[0]
    dd = days[tr]
    yr = np.array([d.year for d in dd])

    etas = np.load(args.etas / "labels.npz")
    e_cells = list(etas["cells"])
    g_cells = list(f["cells"])
    both_cells = [c for c in g_cells if c in e_cells]
    gi = np.array([g_cells.index(c) for c in both_cells])
    ei = np.array([e_cells.index(c) for c in both_cells])
    X0 = xall[gi][:, tr]                                               # C x Dt x F
    Ow, Ew = window_counts({k: etas[k][ei] if etas[k].ndim == 2 and k != "days" else etas[k]
                            for k in etas.files}, list(dd))
    C, Dt, _ = X0.shape
    print(f"{C} cells in both grids ({len(g_cells)} GNSS, {len(e_cells)} ETAS); {Dt} train issue days; "
          f"{int(Ow.sum())} event-windows over kept cell-days", flush=True)

    gcols = [names.index(n) for n in Z + STRAIN + SCATTER + ["n_gnss"]]
    rng = np.random.default_rng(20261130)
    out = {"cells": C, "issue_days": Dt, "models": {}, "null": {m: [] for m in ("gnss", "both")}}
    for run in range(args.shift_null + 1):
        X = X0
        if run > 0:
            X = X0.copy()
            for c in range(C):
                X[c][:, gcols] = np.roll(X0[c][:, gcols], int(rng.integers(365, Dt - 365)), axis=0)
        flat, O, off, did, _ = prepare(X, names, Ow, Ew)
        res = {}
        for model in (MODELS if run == 0 else ("gnss", "both")):
            gain, fold = loyo_gain(design(flat, names, model), O, off, did, yr, dd)
            res[model] = {"gain_per_event": round(gain, 4), "fold_gain": fold}
        if run == 0:
            out["models"] = res
            out["rows"] = int(len(O))
            out["event_windows"] = int(O.sum())
            out["windows"] = int(len(np.unique(did)))
            print(json.dumps(res, indent=1), flush=True)
        else:
            for m in ("gnss", "both"):
                out["null"][m].append(res[m]["gain_per_event"])
            print(f"null run {run}: " + " ".join(f"{m} {res[m]['gain_per_event']}" for m in ("gnss", "both")),
                  flush=True)
    if args.shift_null:
        for m in ("gnss", "both"):
            v = np.array(out["null"][m])
            real = out["models"][m]["gain_per_event"]
            out[m + "_null_mean"] = round(float(v.mean()), 4)
            out[m + "_null_p95"] = round(float(np.quantile(v, 0.95)), 4)
            out[m + "_share_null_ge_real"] = round(float((v >= real).mean()), 3)
        # GNSS added to the rivals: both minus rivals, against the same difference under the null
        diff = np.array(out["null"]["both"]) - out["models"]["rivals"]["gain_per_event"]
        out["both_minus_rivals"] = round(out["models"]["both"]["gain_per_event"]
                                         - out["models"]["rivals"]["gain_per_event"], 4)
        out["both_minus_rivals_null_p95"] = round(float(np.quantile(diff, 0.95)), 4)
    args.out.mkdir(parents=True, exist_ok=True)
    out.update(tool="gnss_forecasting.etas_contrast", argv=sys.argv, commit=git_commit(), seed=20261130,
               penalty=PENALTY,
               versions={"python": platform.python_version(), "numpy": np.__version__},
               inputs={str(args.features): sha256(args.features),
                       "labels.npz": sha256(args.labels / "labels.npz"),
                       "etas labels.npz": sha256(args.etas / "labels.npz")},
               written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    name = "shift_null.json" if args.shift_null else "summary.json"
    tmp = args.out / (name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(args.out / name)
    if out["event_windows"] == 0:
        print("no events in any scored window", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in out.items() if k not in ("null", "argv", "models")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
