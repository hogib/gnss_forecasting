"""Superposed-epoch stacks: does a station measure change as an earthquake approaches? Train years only.

    uv run python -u -m gnss_forecasting.stack --out runs/stack/v2
    uv run python -u -m gnss_forecasting.stack --out runs/stack/v2_recon --measure-file data/features/recon_z.npz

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

Statistic: for a station and an end day d, st = mean of the measure over days d-30 .. d-1 (LATE) minus its mean
over d-120 .. d-91 (EARLY); day d itself is never used (its daily solution holds the event). Event value: mean
of st over the event's station set; area statistic S: mean over its events.

Null (second version, 2026-11-29, after the first one, one fake year drawn per event, gave p ~ 0.001 for M4
GNSS in both directions): every configuration moves ALL events of the area together, by the same cyclic shift
of k = 1 .. 4 years within the five train years plus the same jitter j = -NULL_JITTER .. NULL_JITTER days, so
events that cluster in time stay clustered. A fake 120-day window must lie in the train years and avoid the
blocked spans (every M >= GUARD_MAG within GUARD_KM: STACK_DAYS before to min(GK time, 365 d) after; every
M >= MIN_MAG within NEAR_KM, the event itself included: the STACK_DAYS before it); an event with no admissible
window in a configuration sits that configuration out. Paired stations: an event's station set is fixed, the
stations within STACK_KM whose st is defined on the real day and on the jitter-0 day of every admissible year
shift (second version; third version below). Two-sided p = (1 + #{|S0 - mean S0| >= |S - mean S0|}) /
(1 + configurations). Only 4 year shifts are
independent; the jitter adds resolution, not independence, so the placebo check decides whether p is usable.

Placebo check: N_PLACEBO fake event lists, each the real list moved by one common cyclic offset of days (offsets
within PLACEBO_GAP days of a whole number of cycles excluded), with events whose fake window is not admissible
dropped; each goes through the same test. The test of an area and measure counts as calibrated when the share of
placebo p < 0.05 is at most the binomial 97.5% point for N_PLACEBO draws at 0.05. Holm over the eligible areas x
measures; a result is read only where calibrated. The M >= 5 subset and the distance bins (0-NEAR_KM,
NEAR_KM-STACK_KM) are reported, not tested.

Third version (2026-11-29, chosen by the user as option A after the second version's results had been seen, and
declared here before it was run): the full pairing cost most events (a station needed data in all five train
years), so a station now joins an event's set when its st is defined on the real day and on the jitter-0 day of
at least MIN_SHIFTS admissible year shifts (all of them when fewer are admissible). In each configuration the
stations of the set without a value that day are skipped. Everything else is unchanged.

Writes OUT/summary.json (counts, S, p, Holm, placebo rates, eligibility, provenance), OUT/curves.csv (mean curve
and null band per lag), OUT/placebo.csv, OUT/events.csv and OUT/areas.json. Exits 1 when no area is eligible.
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
from scipy.stats import binom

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
MIN_LAGS = 20                        # values needed in each of LATE and EARLY for st
NULL_JITTER = 45
N_YEARS = P.VAL_START.year - P.DEV_START.year
N_PLACEBO = 200
PLACEBO_GAP = 60
PLACEBO_SEED = 20261129
SUBSET_MAG = 5.0
MIN_SHIFTS = 2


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


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for r, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - r) * p[k]))
        out[k] = run
    return out

def station_stat(m: np.ndarray) -> np.ndarray:
    """st (S, D): LATE mean minus EARLY mean of m over the days before each day."""
    s1, n1 = F.window_sum(m, LATE[1], LATE[0])
    s2, n2 = F.window_sum(m, EARLY[1], EARLY[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n1 >= MIN_LAGS) & (n2 >= MIN_LAGS), s1 / n1 - s2 / n2, np.nan)


def shift_years(day: dt.date, k: int) -> dt.date:
    """day moved by k years, cyclically within the train years."""
    y = P.DEV_START.year + (day.year - P.DEV_START.year + k) % N_YEARS
    try:
        return day.replace(year=y)
    except ValueError:                                               # 29 February
        return dt.date(y, 2, 28)


class Days:
    """Day indices of the cube (train years only) and the admissibility of fake windows."""

    def __init__(self, cube_days: list[dt.date]):
        self.first = cube_days[0]
        self.n = len(cube_days)
        self.lo = (P.DEV_START - self.first).days

    def index(self, d: dt.date) -> int:
        return (d - self.first).days

    def admissible(self, idx: np.ndarray, cblocked: np.ndarray) -> np.ndarray:
        """idx: end days; cblocked: cumulative sum of the event's blocked days (length n + 1)."""
        idx = np.asarray(idx)
        ok = (idx >= max(self.lo, STACK_DAYS)) & (idx < self.n)
        i = np.where(ok, idx, STACK_DAYS)
        return ok & (cblocked[i] - cblocked[i - STACK_DAYS] == 0)


JIT = np.arange(-NULL_JITTER, NULL_JITTER + 1)


def event_test(st, days: Days, stations, cblocked, d: dt.date):
    """Real value, null values (configurations (k, j), k = 1 .. N_YEARS - 1) and the station set of one event."""
    di = days.index(d)
    base = [days.index(shift_years(d, k)) for k in range(1, N_YEARS)]
    ok0 = days.admissible(np.array(base), cblocked)
    if not ok0.any() or not (0 <= di < days.n):
        return None
    keep = stations[np.isfinite(st[stations, di])]
    shifts = np.array(base)[ok0]
    have = np.isfinite(st[np.ix_(keep, shifts)]).sum(axis=1)
    keep = keep[have >= min(MIN_SHIFTS, len(shifts))]
    if len(keep) == 0:
        return None
    idx = (np.array(base)[:, None] + JIT[None, :]).reshape(-1)
    adm = days.admissible(idx, cblocked)
    vals = np.full(len(idx), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vals[adm] = np.nanmean(st[np.ix_(keep, idx[adm])], axis=0)
    return float(st[keep, di].mean()), vals, keep


def area_test(st, days: Days, ev, cblocked, real_days):
    """S, null S0 per configuration, p and the per-event details over the events with a result."""
    res = [event_test(st, days, e["stations_sel"], cb, d) for e, cb, d in zip(ev, cblocked, real_days)]
    used = [(e, r) for e, r in zip(ev, res) if r is not None]
    if not used:
        return None
    real = np.array([r[0] for _, r in used])
    null = np.stack([r[1] for _, r in used])                         # events x configurations
    enough = np.isfinite(null).sum(axis=0) >= max(1, len(used) // 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S0 = np.nanmean(null[:, enough], axis=0)
    S, mu = float(real.mean()), float(S0.mean())
    p = (1 + int((np.abs(S0 - mu) >= abs(S - mu)).sum())) / (1 + len(S0))
    return {"n_events": len(used), "S": S, "null_mean": mu, "null_sd": float(S0.std()), "p": p,
            "n_config": int(len(S0)), "used": used, "enough": enough}


def placebo_days(ev, offset: int) -> list[dt.date]:
    span = (P.VAL_START - P.DEV_START).days
    return [P.DEV_START + dt.timedelta(days=((e["day"] - P.DEV_START).days + offset) % span) for e in ev]


def mean_curves(m, days: Days, used, enough):
    """Mean curve over events (lags 1 .. STACK_DAYS) and the null band of the configurations."""
    lags = np.arange(1, STACK_DAYS + 1)
    real, nulls = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for e, (_, _, keep) in used:
            di = days.index(e["day"])
            real.append(np.nanmean(m[np.ix_(keep, di - lags)], axis=0))
            base = np.array([days.index(shift_years(e["day"], k)) for k in range(1, N_YEARS)])
            idx = (base[:, None] + JIT[None, :]).reshape(-1)[enough]
            adm = days.admissible(idx, e["cb"])
            c = np.full((len(idx), STACK_DAYS), np.nan)
            for q in np.where(adm)[0]:
                c[q] = np.nanmean(m[np.ix_(keep, idx[q] - lags)], axis=0)
            nulls.append(c)
        return np.nanmean(real, axis=0), np.nanpercentile(np.nanmean(nulls, axis=0), [2.5, 50, 97.5], axis=0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog/emsc_m3.csv"))
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--measure-file", type=Path, help="extra station measures (npz: stations, days, names, M)")
    ap.add_argument("--only-extra", action="store_true", help="stack only the measures of --measure-file")
    ap.add_argument("--placebo", type=int, default=N_PLACEBO, help="placebo lists (0 skips the check)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cube = np.load(args.cube)
    sc = np.load(args.scatter)
    assert list(sc["stations"]) == list(cube["stations"]) and list(sc["days"]) == list(cube["days"])
    all_days = [dt.date.fromisoformat(d) for d in cube["days"]]
    nd = sum(d < P.VAL_START for d in all_days)                        # nothing from the validation years on
    cube_days = all_days[:nd]
    days = Days(cube_days)
    cube_d = {k: cube[k] for k in ("lat", "lon")} | {"pos": cube["pos"][:, :nd], "step": cube["step"][:, :nd]}
    names, M = [], np.zeros((len(cube["stations"]), nd, 0), dtype=np.float32)
    if not args.only_extra:
        names, M = station_measures(cube_d, sc["lsc"][:, :nd])
    if args.measure_file:
        x = np.load(args.measure_file)
        assert list(x["stations"]) == list(cube["stations"])
        xd = [dt.date.fromisoformat(d) for d in x["days"]]
        assert len(xd) >= nd and xd[:nd] == cube_days, "extra measures must start on the cube's first day"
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
    print(json.dumps({"counts": counts, "eligible": eligible}), flush=True)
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

    for r in use:
        if r["area"] in eligible and r["covered"]:
            r["cb"] = np.concatenate([[0], np.cumsum(blocked_days(r, big, cube_days))])
    span = (P.VAL_START - P.DEV_START).days
    rng = np.random.default_rng(PLACEBO_SEED)
    offsets = []
    while len(offsets) < args.placebo:
        o = int(rng.integers(1, span))
        if min(o, span - o) > PLACEBO_GAP:
            offsets.append(o)
    bound = binom.ppf(0.975, max(args.placebo, 1), 0.05) / max(args.placebo, 1)

    tests, report, curves, plac_rows = {}, {}, [], []
    for a in eligible:
        ev_all = [r for r in use if r["area"] == a and r["covered"]]
        for j, name in enumerate(names):
            m = M[..., j]
            st = station_stat(m)
            variants = {"all": (ev_all, None),
                        f"m{SUBSET_MAG:g}+": ([r for r in ev_all if r["mag"] >= SUBSET_MAG], None),
                        f"0-{NEAR_KM:g}km": (ev_all, lambda e: e["dist"][e["stations"]] <= NEAR_KM),
                        f"{NEAR_KM:g}-{STACK_KM:g}km": (ev_all, lambda e: e["dist"][e["stations"]] > NEAR_KM)}
            for v, (evs, sel) in variants.items():
                ev = [r | {"stations_sel": r["stations"] if sel is None else r["stations"][sel(r)]} for r in evs]
                key = f"{a}/{name}/{v}"
                res = area_test(st, days, ev, [r["cb"] for r in ev], [r["day"] for r in ev]) if ev else None
                if res is None:
                    report[key] = {"n_events": 0}
                    continue
                report[key] = {"n_events": res["n_events"], "S": round(res["S"], 4),
                               "null_mean": round(res["null_mean"], 4), "null_sd": round(res["null_sd"], 4),
                               "z_vs_null": round((res["S"] - res["null_mean"]) / res["null_sd"], 2)
                               if res["null_sd"] > 0 else None,
                               "p_two_sided": round(res["p"], 4), "configurations": res["n_config"]}
                if v == "all":
                    c, band = mean_curves(m, days, res["used"], res["enough"])
                    for L in range(STACK_DAYS):
                        curves.append([a, name, v, L + 1, c[L], *band[:, L]])
                    tests[key] = res["p"]
                    ps = []
                    for o in offsets:
                        pd_ = placebo_days(ev, o)
                        okp = [days.admissible(np.array([days.index(d)]), r["cb"])[0] for r, d in zip(ev, pd_)]
                        evp = [r for r, k in zip(ev, okp) if k]
                        rp = area_test(st, days, evp, [r["cb"] for r in evp],
                                       [d for d, k in zip(pd_, okp) if k]) if evp else None
                        if rp is not None:
                            ps.append(rp["p"])
                            plac_rows.append([a, name, o, rp["n_events"], round(rp["p"], 4)])
                    if ps:
                        ps = np.array(ps)
                        report[key] |= {"placebo_n": len(ps), "placebo_share_p05": round(float((ps < 0.05).mean()), 3),
                                        "placebo_share_p01": round(float((ps < 0.01).mean()), 3),
                                        "calibrated": bool((ps < 0.05).mean() <= bound)}
                print(f"{key:30s} " + json.dumps(report[key]), flush=True)
    for k, v in holm(tests).items():
        report[k]["p_holm"] = round(v, 4)
    with open(args.out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["area", "measure", "subset", "lag_days", "mean", "null_p2.5", "null_p50", "null_p97.5"])
        for row in curves:
            w.writerow(row[:4] + [None if not np.isfinite(x) else round(float(x), 4) for x in row[4:]])
    with open(args.out / "placebo.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["area", "measure", "offset_days", "n_events", "p"])
        w.writerows(plac_rows)
    inputs = {"catalog": sha256(args.catalog), "cube": sha256(args.cube), "scatter": sha256(args.scatter)}
    if args.measure_file:
        inputs["measure_file"] = sha256(args.measure_file)
    summary = {"tool": "gnss_forecasting.stack", "argv": sys.argv, "commit": git_commit(),
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "inputs": inputs, "measures": names, "eligible": eligible, "counts": counts,
               "tested": sorted(tests), "placebo_bound_share_p05": round(float(bound), 4), "results": report,
               "constants": {k: globals()[k] for k in ("MIN_MAG", "STACK_DAYS", "STACK_KM", "NEAR_KM", "COVER_DAYS",
                                                         "GUARD_MAG", "GUARD_KM", "GUARD_DAYS", "LATE", "EARLY",
                                                         "MIN_COVERED_EVENTS", "MIN_LAGS", "NULL_JITTER", "N_YEARS",
                                                         "N_PLACEBO", "PLACEBO_GAP", "PLACEBO_SEED", "SUBSET_MAG",
                                                         "MIN_SHIFTS")},
               "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, args.out / "summary.json")
    print(json.dumps({k: report[k] for k in sorted(tests)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
