"""Completeness of the EMSC M >= 3 catalog by year and tectonic area, before the validation years.

    uv run python -m gnss_forecasting.completeness --catalog data/catalog/emsc_m3.csv --out runs/completeness/v1

The rivals (features.py: n7, n30, bg30 count EMSC M >= 3 within 50 km) and the stack events (stack.py: M >= 4
mainshocks) assume the catalog is complete at those magnitudes and that its magnitudes mean the same thing in
every year. This checks both on the events of --start (default 2004-01-01, the start of bg30) up to the end of
the train years; nothing from the validation or test years is read (the file is sorted in time).

Per group (year; area over 2009-2013; area and year; reported magnitude type and year):
  n, n_ge35, n_ge4      events of M >= 3.0, 3.5 and 4.0
  mc_maxc               maximum curvature: the 0.1-unit magnitude bin with the most events (ties: the lowest).
                        The catalog is cut at 3.0, so 3.0 means "complete down to 3.0 or below, as far as this
                        can tell"; a value above 3.0 means the catalog is incomplete at 3.0. No correction is
                        added to it.
  mc_sd                 standard deviation of mc_maxc over BOOT bootstrap resamples of the group's events
  b_35                  b-value from the events of M >= 3.5 by maximum likelihood for 0.1-unit bins,
                        log10(e) / (mean(M) - (3.5 - 0.05)), with its standard error b / sqrt(n)
  ratio_obs, ratio_gr   events in [3.0, 3.5) over events in [3.5, 4.0), observed and as b_35 predicts
                        (10^(0.5 b)) for a complete catalog
  completeness_35       ratio_obs / ratio_gr: about 1 when the catalog is complete at 3.0 with the b of M >= 3.5,
                        below 1 when events of 3.0-3.4 are missing
Groups with fewer than MIN_N events get counts only.

Writes OUT/summary.json and OUT/provenance.json (argv, parameters, commit, versions, input hash). Refuses an
existing OUT. Exits nonzero when no event is read.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from . import protocol as P
from .areas import area_of
from .fetch_kenv import git_commit, sha256

DM = 0.1
CUT = 3.0
BOOT = 200
MIN_N = 50
SEED = 20261206
TRAIN_YEARS = list(range(P.DEV_START.year, P.VAL_START.year))
TYPES = {"md": "MD", "ml": "ML", "mb": "mb", "mw": "Mw", "ms": "Ms"}


def read(path: Path, start: dt.date) -> list[dict]:
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            t = dt.datetime.fromisoformat(r["time"])
            if t.date() >= P.VAL_START:
                break                                       # sorted in time: nothing from validation or test
            if t.date() < start:
                continue
            lat, lon = float(r["latitude"]), float(r["longitude"])
            out.append({"year": t.year, "mag": float(r["magnitude"]), "lat": lat, "lon": lon,
                        "type": TYPES.get(r["mag_type"].lower(), "other"), "area": area_of(lat, lon) or "outside"})
    return out


def bins(m: np.ndarray) -> np.ndarray:
    """Magnitudes as integer 0.1-unit bins (3.0 -> 30)."""
    return np.round(np.asarray(m, dtype=float) / DM).astype(int)


def maxc(m: np.ndarray) -> float:
    """Maximum curvature: the bin with the most events, the lowest one on a tie."""
    b = bins(m)
    vals, counts = np.unique(b, return_counts=True)
    return round(float(vals[np.argmax(counts)] * DM), 1)


def b_value(m: np.ndarray, mc: float) -> tuple[float, float, int]:
    """Maximum-likelihood b for binned magnitudes at or above mc, its standard error and the count."""
    k = bins(m) >= round(mc / DM)
    n = int(k.sum())
    if n < 2:
        return float("nan"), float("nan"), n
    excess = float(np.mean(bins(m)[k] * DM)) - (mc - DM / 2)
    b = math.log10(math.e) / excess
    return b, b / math.sqrt(n), n


def describe(m: np.ndarray, rng: np.random.Generator) -> dict:
    m = np.asarray(m, dtype=float)
    b10 = bins(m)
    out = {"n": int(len(m)), "n_ge35": int((b10 >= 35).sum()), "n_ge4": int((b10 >= 40).sum())}
    if len(m) < MIN_N:
        return out
    boot = [maxc(rng.choice(m, len(m))) for _ in range(BOOT)]
    b, se, n35 = b_value(m, 3.5)
    lo, hi = int(((b10 >= 30) & (b10 < 35)).sum()), int(((b10 >= 35) & (b10 < 40)).sum())
    ratio_obs = lo / hi if hi else float("nan")
    ratio_gr = 10 ** (0.5 * b) if np.isfinite(b) else float("nan")
    out.update(mc_maxc=maxc(m), mc_sd=round(float(np.std(boot)), 3), b_35=round(b, 3), b_35_se=round(se, 3),
               ratio_obs=round(ratio_obs, 3), ratio_gr=round(ratio_gr, 3),
               completeness_35=round(ratio_obs / ratio_gr, 3))
    return out


def summarise(events: list[dict]) -> dict:
    rng = np.random.default_rng(SEED)
    mag = np.array([e["mag"] for e in events])
    year = np.array([e["year"] for e in events])
    area = np.array([e["area"] for e in events])
    typ = np.array([e["type"] for e in events])
    train = np.isin(year, TRAIN_YEARS)
    out = {"by_year": {}, "by_area_train": {}, "by_area_year": {}, "by_type_year": {}}
    for y in sorted(set(year.tolist())):
        out["by_year"][str(y)] = describe(mag[year == y], rng)
    for a in sorted(set(area.tolist())):
        out["by_area_train"][a] = describe(mag[train & (area == a)], rng)
        out["by_area_year"][a] = {str(y): describe(mag[(area == a) & (year == y)], rng) for y in TRAIN_YEARS}
    for y in sorted(set(year.tolist())):
        sel = year == y
        out["by_type_year"][str(y)] = {t: int((typ[sel] == t).sum()) for t in sorted(set(typ[sel].tolist()))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog/emsc_m3.csv"))
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        print(f"{args.out} exists: not overwritten", file=sys.stderr)
        return 2
    events = read(args.catalog, dt.date.fromisoformat(args.start))
    if not events:
        print("no event read", file=sys.stderr)
        return 1
    summary = summarise(events)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.mkdir(parents=True)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = {"tool": "gnss_forecasting.completeness", "argv": sys.argv, "commit": git_commit(),
            "parameters": {"start": args.start, "end_excluded": P.VAL_START.isoformat(), "dm": DM, "cut": CUT,
                           "boot": BOOT, "min_n": MIN_N, "seed": SEED},
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "inputs": {str(args.catalog): sha256(args.catalog)}, "events": len(events),
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=1))
    tmp.rename(args.out)
    for y, r in summary["by_year"].items():
        print(y, json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
