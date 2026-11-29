"""Superposed-epoch stacks: does a station measure change as an earthquake approaches? Train years only.

    uv run python -u -m gnss_forecasting.stack --out runs/stack/v1
    uv run python -u -m gnss_forecasting.stack --out runs/stack/v1_recon --measure-file data/features/recon_z.npz

Declared on 2026-11-29 before any stack was computed (decided with the user: localised by tectonic area,
areas without enough covered events are neither tested nor trained on).

Events: EMSC M >= MIN_MAG, epicentre in an area of areas.py, in the train years (2009-01-01 .. 2013-12-31),
Gardner-Knopoff mainshocks (not inside the window of an earlier catalog event at least as large), and clean: no
other M >= GUARD_MAG within GUARD_KM in the GUARD_DAYS before (so no earlier large event's aftershocks or
postseismic motion stands in for a precursor). The catalog is read only up to the end of the train years.
Covered event: at least one GNSS station within NEAR_KM with daily positions on >= COVER_DAYS of the
STACK_DAYS days before. An area is eligible when it has >= MIN_COVERED_EVENTS covered events; only eligible
areas are stacked and tested (and only they get an area model in deep/normal_runs.py).

Revised 2026-11-29 on event counts alone, before any measure was stacked: the first rules (guard on every
M >= 4 within 100 km, coverage within 30 km) left no area with 15 covered events (3-6 each). The guard now
counts M >= 5 only (an M4 moves a station by well under a micron at these distances and declustering already
removes the aftershocks of larger events) and coverage is within 50 km.

Measures (station x day, causal: the value on day t uses data up to day t only):
  zH30   horizontal 30-day transient z of features.station_anomalies, sqrt(zE^2 + zN^2)
  sH7    horizontal 5-minute scatter z of features.scatter_z
  more from --measure-file (npz: stations, days, names, M stations x days x measures), e.g. deep/recon.py.

Stack: for event e on day d_e and lag L = 1 .. STACK_DAYS, c_e(L) = mean of the measure on day d_e - L over the
stations within STACK_KM (day d_e itself is never used: its daily solution holds the event). Statistic of the
event: s_e = mean c_e over LATE lags minus mean c_e over EARLY lags; of the area: S = mean of s_e.

Null (same season, same stations): each event's fake day is the same day of the year +- NULL_JITTER days in
another train year, and its 120 days must not overlap a blocked span: for every M >= GUARD_MAG event within
GUARD_KM, STACK_DAYS before it to min(GK time window, 365 d) after it; for every M >= MIN_MAG event within NEAR_KM,
the STACK_DAYS before it. NULL_RUNS replicates, each drawing one fake day
per event. Two-sided p = (1 + #{|S0 - mean S0| >= |S - mean S0|}) / (1 + NULL_RUNS). Holm over the eligible
areas x measures of one run. Events with no admissible fake day are dropped from both. The M >= 5 subset and the
distance bins (0-NEAR_KM, NEAR_KM-STACK_KM) are reported, not tested.

Writes OUT/summary.json (counts, S, p, Holm, eligibility, provenance), OUT/curves.csv (mean curve and null band
per lag), OUT/events.csv and OUT/areas.json (the eligible areas). Exits 1 when no area is eligible.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np

from . import features as F
from . import protocol as P
from .areas import AREAS, area_of
from .fetch_kenv import git_commit, sha256
from .labels import haversine_km

MIN_MAG = 4.0
STACK_DAYS = 120
STACK_KM = 100.0
NEAR_KM = 50.0
COVER_DAYS = 90
GUARD_MAG = 5.0
GUARD_KM = 100.0
GUARD_DAYS = 120
LATE = (1, 30)
EARLY = (91, 120)
MIN_COVERED_EVENTS = 15
NULL_RUNS = 1000
NULL_JITTER = 15
NULL_SEED = 20261129
SUBSET_MAG = 5.0
MIN_LAGS = 20                        # finite lags needed in each of LATE and EARLY for s_e


def read_catalog(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            t = dt.datetime.fromisoformat(r["time"])
            if t.date() >= P.VAL_START:
                break
            out.append({"id": r["event_id"], "time": t, "day": t.date(), "mag": float(r["magnitude"]),
                        "lat": float(r["latitude"]), "lon": float(r["longitude"])})
    out.sort(key=lambda e: e["time"])
    return out


def gk_mainshock(cat: list[dict]) -> np.ndarray:
    """True unless inside the Gardner-Knopoff window of an earlier catalog event at least as large."""
    t = np.array([e["time"].timestamp() / 86400 for e in cat])
    m = np.array([e["mag"] for e in cat])
    la = np.array([e["lat"] for e in cat])
    lo = np.array([e["lon"] for e in cat])
    win = np.array([P.gk_window(x) for x in m])                      # km, days per event
    main = np.ones(len(cat), dtype=bool)
    for i in range(len(cat)):
        o = np.where((np.arange(len(cat)) < i) & (m >= m[i]) & (t[i] - t <= win[:, 1]))[0]
        if len(o) and (haversine_km(la[o], lo[o], la[i], lo[i]) <= win[o, 0]).any():
            main[i] = False
    return main


def station_measures(cube, lsc) -> tuple[list[str], np.ndarray]:
    """(names, M stations x days x 2) of zH30 and sH7 over the cube days before the validation years."""
    p = np.transpose(cube["pos"], (0, 2, 1))
    inc = F.increments(p, cube["step"])
    r = F.remove_common_mode(inc, cube["lat"], cube["lon"])
    z = F.station_anomalies(r)[30][1]
    zh = np.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2)
    sc = F.scatter_z(np.transpose(lsc, (0, 2, 1)).astype(np.float64), cube["lat"], cube["lon"])[:, 0]
    return ["zH30", "sH7"], np.stack([zh, sc], axis=-1).astype(np.float32)


def event_table(cat, main, cube_days: list[dt.date], ok_pos, slat, slon):
    """The candidate events (M >= MIN_MAG, train years, in an area, mainshock), with guard and coverage."""
    idx = {d: k for k, d in enumerate(cube_days)}
    big = [e for e in cat if e["mag"] >= GUARD_MAG]
    rows = []
    for e, is_main in zip(cat, main):
        if e["mag"] < MIN_MAG or not (P.DEV_START <= e["day"] < P.VAL_START):
            continue
        a = area_of(e["lat"], e["lon"])
        if a is None:
            continue
        prior = [o for o in big if o is not e and dt.timedelta(0) < e["time"] - o["time"] <= dt.timedelta(GUARD_DAYS)
                 and haversine_km(o["lat"], o["lon"], e["lat"], e["lon"]) <= GUARD_KM]
        d0 = idx[e["day"]]
        dist = haversine_km(e["lat"], e["lon"], slat, slon)
        cov = ok_pos[:, d0 - STACK_DAYS:d0].sum(axis=1) >= COVER_DAYS
        rows.append(e | {"area": a, "main": bool(is_main), "clean": not prior, "d0": d0,
                         "stations": np.where(dist <= STACK_KM)[0], "dist": dist,
                         "covered": bool(((dist <= NEAR_KM) & cov).any())})
    return rows


def blocked_days(e, big, cube_days: list[dt.date]) -> np.ndarray:
    """Boolean over cube days: spans that a fake window of event e must avoid (big: the M >= MIN_MAG events)."""
    first = cube_days[0]
    out = np.zeros(len(cube_days), dtype=bool)
    for o in big:
        km = haversine_km(o["lat"], o["lon"], e["lat"], e["lon"])
        d = (o["day"] - first).days
        if o["mag"] >= GUARD_MAG and km <= GUARD_KM:
            after = int(min(P.gk_window(o["mag"])[1], 365))
            out[max(d - STACK_DAYS, 0):max(min(d + after + 1, len(out)), 0)] = True
        elif km <= NEAR_KM:
            out[max(d - STACK_DAYS, 0):max(min(d + 1, len(out)), 0)] = True
    return out


def fake_days(e, blocked, cube_days: list[dt.date]) -> list[int]:
    """Admissible fake day indices: same day of year +- NULL_JITTER in another train year, clear of blocked."""
    first = cube_days[0]
    out = []
    for y in range(P.DEV_START.year, P.VAL_START.year):
        if y == e["day"].year:
            continue
        try:
            centre = e["day"].replace(year=y)
        except ValueError:                                           # 29 February
            centre = dt.date(y, 2, 28)
        for j in range(-NULL_JITTER, NULL_JITTER + 1):
            d = centre + dt.timedelta(days=j)
            if not (P.DEV_START <= d < P.VAL_START):
                continue
            k = (d - first).days
            if k - STACK_DAYS < 0 or blocked[k - STACK_DAYS:k].any():
                continue
            out.append(k)
    return out


def curve(m: np.ndarray, stations: np.ndarray, d0: int) -> np.ndarray:
    """c(L), L = 1 .. STACK_DAYS: mean over stations of m[s, d0 - L] (NaN where no station has a value)."""
    if len(stations) == 0:
        return np.full(STACK_DAYS, np.nan)
    lags = d0 - np.arange(1, STACK_DAYS + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m[np.ix_(stations, lags)], axis=0)


def statistic(c: np.ndarray) -> float:
    late, early = c[LATE[0] - 1:LATE[1]], c[EARLY[0] - 1:EARLY[1]]
    if np.isfinite(late).sum() < MIN_LAGS or np.isfinite(early).sum() < MIN_LAGS:
        return np.nan
    return float(np.nanmean(late) - np.nanmean(early))


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for r, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - r) * p[k]))
        out[k] = run
    return out


def stack_area(m, ev, cube_days, big, rng, station_sel=None):
    """Real and null stacks of one measure over a list of events -> dict (None when no event is usable)."""
    real_c, real_s, null_c, null_s = [], [], [], []
    for e in ev:
        st = e["stations"] if station_sel is None else e["stations"][station_sel(e)]
        c = curve(m, st, e["d0"])
        s = statistic(c)
        fk = fake_days(e, blocked_days(e, big, cube_days), cube_days)
        fc = [curve(m, st, k) for k in fk]
        fs = [statistic(x) for x in fc]
        keep = [j for j, x in enumerate(fs) if np.isfinite(x)]
        if not np.isfinite(s) or not keep:
            continue
        real_c.append(c), real_s.append(s)
        null_c.append(np.array([fc[j] for j in keep])), null_s.append(np.array([fs[j] for j in keep]))
    n = len(real_s)
    if n == 0:
        return None
    S = float(np.mean(real_s))
    draws = [rng.integers(0, len(x), NULL_RUNS) for x in null_s]
    S0 = np.mean([null_s[i][draws[i]] for i in range(n)], axis=0)              # NULL_RUNS
    C0 = np.nanmean([null_c[i][draws[i]] for i in range(n)], axis=0)           # NULL_RUNS x STACK_DAYS
    mu = S0.mean()
    p = (1 + int((np.abs(S0 - mu) >= abs(S - mu)).sum())) / (1 + NULL_RUNS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        real_curve = np.nanmean(real_c, axis=0)
    return {"n_events": n, "S": round(S, 4), "null_mean": round(float(mu), 4),
            "null_sd": round(float(S0.std()), 4), "p_two_sided": round(p, 4),
            "z_vs_null": round(float((S - mu) / S0.std()), 2) if S0.std() > 0 else None,
            "curve": real_curve, "null_band": np.nanpercentile(C0, [2.5, 50, 97.5], axis=0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog/emsc_m3.csv"))
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--measure-file", type=Path, help="extra station measures (npz: stations, days, names, M)")
    ap.add_argument("--only-extra", action="store_true", help="stack only the measures of --measure-file")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cube = np.load(args.cube)
    sc = np.load(args.scatter)
    assert list(sc["stations"]) == list(cube["stations"]) and list(sc["days"]) == list(cube["days"])
    all_days = [dt.date.fromisoformat(d) for d in cube["days"]]
    nd = sum(d < P.VAL_START for d in all_days)                        # nothing from the validation years on
    cube_days = all_days[:nd]
    cube_d = {k: cube[k] for k in ("lat", "lon")} | {"pos": cube["pos"][:, :nd], "step": cube["step"][:, :nd]}
    names, M = [], np.zeros((len(cube["stations"]), nd, 0), dtype=np.float32)
    if not args.only_extra:
        names, M = station_measures(cube_d, sc["lsc"][:, :nd])
    if args.measure_file:
        x = np.load(args.measure_file)
        assert list(x["stations"]) == list(cube["stations"])
        xd = [dt.date.fromisoformat(d) for d in x["days"]]
        assert xd[:nd] == cube_days[:len(xd)] and len(xd) >= nd, "extra measures must cover the cube days"
        names += list(x["names"])
        M = np.concatenate([M, x["M"][:, :nd].astype(np.float32)], axis=-1)
    if not names:
        print("no measure", file=sys.stderr)
        return 1
    ok_pos = np.isfinite(cube_d["pos"][..., 0])
    slat, slon = cube["lat"], cube["lon"]

    cat = read_catalog(args.catalog)
    main_flags = gk_mainshock(cat)
    big = [e for e in cat if e["mag"] >= MIN_MAG]
    rows = event_table(cat, main_flags, cube_days, ok_pos, slat, slon)
    use = [r for r in rows if r["main"] and r["clean"]]
    counts = {a: {"candidates": sum(r["area"] == a for r in rows),
                  "mainshocks": sum(r["area"] == a and r["main"] for r in rows),
                  "clean_mainshocks": sum(r["area"] == a for r in use),
                  "covered": sum(r["area"] == a and r["covered"] for r in use),
                  "covered_m5": sum(r["area"] == a and r["covered"] and r["mag"] >= SUBSET_MAG for r in use)}
              for a in AREAS}
    eligible = [a for a in AREAS if counts[a]["covered"] >= MIN_COVERED_EVENTS]
    print(json.dumps({"counts": counts, "eligible": eligible}, indent=1), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "areas.json").write_text(json.dumps({"eligible": eligible, "rule": f"covered clean mainshocks "
                                                     f">= {MIN_COVERED_EVENTS}", "counts": counts}, indent=2))
    with open(args.out / "events.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "time", "mag", "lat", "lon", "area", "mainshock", "clean", "covered",
                    "stations_100km", "eligible_area"])
        for r in rows:
            w.writerow([r["id"], r["time"].isoformat(), r["mag"], r["lat"], r["lon"], r["area"], int(r["main"]),
                        int(r["clean"]), int(r["covered"]), len(r["stations"]), int(r["area"] in eligible)])
    if not eligible:
        print("no area is eligible", file=sys.stderr)
        return 1

    rng = np.random.default_rng(NULL_SEED)
    tests, report, curves = {}, {}, []
    for a in eligible:
        ev = [r for r in use if r["area"] == a and r["covered"]]
        for j, name in enumerate(names):
            m = M[..., j]
            variants = {"all": (ev, None),
                        f"m{SUBSET_MAG:g}+": ([r for r in ev if r["mag"] >= SUBSET_MAG], None),
                        f"0-{NEAR_KM:g}km": (ev, lambda e: e["dist"][e["stations"]] <= NEAR_KM),
                        f"{NEAR_KM:g}-{STACK_KM:g}km": (ev, lambda e: e["dist"][e["stations"]] > NEAR_KM)}
            for v, (evs, sel) in variants.items():
                res = stack_area(m, evs, cube_days, big, rng, sel)
                key = f"{a}/{name}/{v}"
                if res is None:
                    report[key] = {"n_events": 0}
                    continue
                for L in range(STACK_DAYS):
                    curves.append([a, name, v, L + 1, res["curve"][L], *res["null_band"][:, L]])
                report[key] = {k: res[k] for k in ("n_events", "S", "null_mean", "null_sd", "z_vs_null",
                                                   "p_two_sided")}
                if v == "all":
                    tests[key] = res["p_two_sided"]
                print(f"{key:32s} " + json.dumps(report[key]), flush=True)
    adj = holm(tests)
    for k, v in adj.items():
        report[k]["p_holm"] = round(v, 4)
    with open(args.out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["area", "measure", "subset", "lag_days", "mean", "null_p2.5", "null_p50", "null_p97.5"])
        for row in curves:
            w.writerow(row[:4] + [None if not np.isfinite(x) else round(float(x), 4) for x in row[4:]])
    inputs = {"catalog": sha256(args.catalog), "cube": sha256(args.cube), "scatter": sha256(args.scatter)}
    if args.measure_file:
        inputs["measure_file"] = sha256(args.measure_file)
    summary = {"tool": "gnss_forecasting.stack", "argv": sys.argv, "commit": git_commit(),
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "inputs": inputs, "measures": names, "eligible": eligible, "counts": counts,
               "tested": sorted(tests), "results": report,
               "constants": {k: globals()[k] for k in ("MIN_MAG", "STACK_DAYS", "STACK_KM", "NEAR_KM", "COVER_DAYS",
                                                         "GUARD_MAG", "GUARD_KM", "GUARD_DAYS", "LATE", "EARLY",
                                                         "MIN_COVERED_EVENTS", "NULL_RUNS", "NULL_JITTER",
                                                         "NULL_SEED", "SUBSET_MAG", "MIN_LAGS")},
               "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, args.out / "summary.json")
    print(json.dumps({k: report[k] for k in sorted(tests)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
