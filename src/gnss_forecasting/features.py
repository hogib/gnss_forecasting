"""Features of every cell and issue day of the development years: GNSS residual transients and the rivals.

    uv run python -m gnss_forecasting.features --cube data/cube/cube.npz --labels data/labels \
        --emsc data/catalog/emsc_m3.csv --events catalog/events_m5_usgs.csv --out data/features/features.npz

Every feature of issue day t uses data up to the end of day t only.

GNSS (from the cube; days are the last axis everywhere):
  1. Daily increments of east, north and up. An increment is dropped when either day is missing, when a step of
     NGL's list falls on that day or the day before, or when it exceeds OUTLIER_H_MM / OUTLIER_U_MM.
  2. Common mode: for station s on day d, the mean over stations more than FAR_KM away of their increment on d
     minus their own trailing velocity (mean increment over the VEL_DAYS days before d). Needs FAR_MIN stations.
     r = increment - common mode.
  3. For issue day t and window W (WINDOWS): the residual displacement of the last W days (sum of r, scaled to
     W days, needing COVERAGE of them) minus W times the station's baseline velocity (mean r over
     [t - BASE_GAP - BASE_DAYS + 1, t - BASE_GAP], at least BASE_MIN days): the anomaly A (mm). z = A over the
     standard deviation of the same W-day sums over the baseline days (at least SIGMA_MIN of them).
  4. Per cell, over the stations within STATION_RADIUS_KM: largest horizontal z (sqrt(zE^2 + zN^2)) at each W,
     largest |z| of up at each W, and from the 90-day horizontal anomalies a uniform strain fit (at least
     STRAIN_MIN stations): |dilatation| and maximum shear in nanostrain, as log10(1 + x). n_gnss = stations with
     a 90-day horizontal z.
  5. Sub-daily scatter (scatter.py: log10 robust spread of the 5-minute positions per day): horizontal (mean of
     east and north) and up, minus the same day's mean over stations more than FAR_KM away; z of the mean of the
     last SCATTER_DAYS days against the baseline days, as in 3. Per cell: largest z of each (sH7, sU7).
Rivals:
  rate      log10 of the Gaussian-weighted (RATE_SIGMA_KM) count of M >= 5 events of the list since RATE_START,
            per year, up to day t (plus RATE_FLOOR)
  n7, n30   log10(1 + EMSC M >= 3 events within SMALL_RADIUS_KM of the cell centre in the last 7 / 30 days)
  bg30      log10(1 + the average 30-day count of the same since EMSC_START)
EMSC events from the test years are not read.

Writes OUT (npz): cells, days (issue days, ISO), names, X (cells x days x features, float32, NaN where not
defined) and OUT with .provenance.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from . import protocol as P
from .fetch_kenv import git_commit, sha256
from .labels import haversine_km

OUTLIER_H_MM = 15.0
OUTLIER_U_MM = 40.0
FAR_KM = 200.0
FAR_MIN = 5
VEL_DAYS = 730
VEL_MIN = 180
WINDOWS = (30, 90)
COVERAGE = 0.7
BASE_GAP = 90
BASE_DAYS = 731
BASE_MIN = 180
SIGMA_MIN = 100
STRAIN_MIN = 4
RATE_SIGMA_KM = 50.0
RATE_START = dt.date(1990, 1, 1)
RATE_FLOOR = 1e-3
SMALL_RADIUS_KM = 50.0
EMSC_START = dt.date(2004, 1, 1)
KM_PER_DEG = 111.19

GNSS_NAMES = ["zH30", "zH90", "zU30", "zU90", "dil90", "shear90", "n_gnss", "sH7", "sU7"]
SCATTER_DAYS = 7
SCATTER_MIN = 5
RIVAL_NAMES = ["rate", "n7", "n30", "bg30"]


def window_sum(x: np.ndarray, lo: int, hi: int):
    """Sum and count of the finite values of x (days on the last axis) over days [t - lo, t - hi] for every t."""
    v = np.isfinite(x)
    zero = np.zeros(x.shape[:-1] + (1,))
    c = np.concatenate([zero, np.cumsum(np.where(v, x, 0.0), axis=-1)], axis=-1)
    n = np.concatenate([zero, np.cumsum(v, axis=-1)], axis=-1)
    t = np.arange(x.shape[-1])
    a = np.clip(t - lo, 0, None)
    b = t - hi + 1
    ok = b > a
    a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    s = np.where(ok, c[..., b] - c[..., a], 0.0)
    m = np.where(ok, n[..., b] - n[..., a], 0)
    return s, m


def trailing_mean(x, lo, hi, min_n):
    s, n = window_sum(x, lo, hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_n, s / n, np.nan)


def increments(pos: np.ndarray, step: np.ndarray) -> np.ndarray:
    """pos (S, 3, D) mm, step (S, D) -> increments (S, 3, D), NaN where not to be used."""
    inc = np.full_like(pos, np.nan)
    inc[..., 1:] = pos[..., 1:] - pos[..., :-1]
    bad = step.copy()
    bad[:, 1:] |= step[:, :-1]
    inc[np.broadcast_to(bad[:, None, :], inc.shape)] = np.nan
    with np.errstate(invalid="ignore"):
        inc[:, :2][np.abs(inc[:, :2]) > OUTLIER_H_MM] = np.nan
        inc[:, 2][np.abs(inc[:, 2]) > OUTLIER_U_MM] = np.nan
    return inc


def remove_common_mode(inc: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """r = inc minus the mean over far stations of (their increment - their trailing velocity), same day."""
    vel = trailing_mean(inc, VEL_DAYS, 1, VEL_MIN)
    y = inc - vel
    valid = np.isfinite(y)
    y0 = np.where(valid, y, 0.0)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    far = (d > FAR_KM).astype(float)
    num = np.einsum("sf,fcd->scd", far, y0)
    cnt = np.einsum("sf,fcd->scd", far, valid.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        cm = np.where(cnt >= FAR_MIN, num / cnt, np.nan)
    return inc - cm


def station_anomalies(r: np.ndarray) -> dict:
    """{W: (A, z)} with A, z of shape (S, 3, D)."""
    vhat = trailing_mean(r, BASE_GAP + BASE_DAYS - 1, BASE_GAP, BASE_MIN)
    out = {}
    for w in WINDOWS:
        s, n = window_sum(r, w - 1, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(n >= COVERAGE * w, s * w / n, np.nan)
        a = q - w * vhat
        m1 = trailing_mean(q, BASE_GAP + BASE_DAYS - 1, BASE_GAP, SIGMA_MIN)
        m2 = trailing_mean(q ** 2, BASE_GAP + BASE_DAYS - 1, BASE_GAP, SIGMA_MIN)
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
            z = np.where(sd > 0, a / sd, np.nan)
        out[w] = (a, z)
    return out


def _nanmax(x, axis):
    with np.errstate(invalid="ignore"):
        allnan = ~np.isfinite(x).any(axis=axis)
        m = np.nanmax(np.where(np.isfinite(x), x, -np.inf), axis=axis)
    return np.where(allnan, np.nan, m)


def strain(ae: np.ndarray, an: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Uniform strain from displacements ae, an (k stations x D days, mm) at x, y (km): |dilatation| and
    maximum shear in microstrain, NaN with fewer than STRAIN_MIN stations or a degenerate geometry."""
    ok = np.isfinite(ae) & np.isfinite(an)
    w = ok.astype(float)
    g = np.stack([np.ones_like(x), x, y], axis=1)                     # k x 3
    gtg = np.einsum("kd,ki,kj->dij", w, g, g)                           # D x 3 x 3
    be = np.einsum("kd,ki,kd->di", w, g, np.where(ok, ae, 0.0))
    bn = np.einsum("kd,ki,kd->di", w, g, np.where(ok, an, 0.0))
    nk = w.sum(axis=0)
    good = nk >= STRAIN_MIN
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cond = np.full(len(nk), np.inf)
        cond[good] = np.linalg.cond(gtg[good])
    good &= cond < 1e8
    dil = np.full(len(nk), np.nan)
    shear = np.full(len(nk), np.nan)
    if good.any():
        pe = np.linalg.solve(gtg[good], be[good][..., None])[..., 0]
        pn = np.linalg.solve(gtg[good], bn[good][..., None])[..., 0]
        lxx, lxy, lyx, lyy = pe[:, 1], pe[:, 2], pn[:, 1], pn[:, 2]
        dil[good] = np.abs(lxx + lyy)
        shear[good] = np.sqrt(((lxx - lyy) / 2) ** 2 + ((lxy + lyx) / 2) ** 2)
    return dil, shear


def scatter_z(lsc: np.ndarray, lat, lon) -> np.ndarray:
    """lsc (S, 3, D) log10 scatter -> z (S, 2, D) of horizontal and up scatter, network part removed."""
    import warnings
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)                  # days with no horizontal value
        v = np.stack([np.nanmean(lsc[:, :2], axis=1), lsc[:, 2]], axis=1)
    valid = np.isfinite(v)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    far = (d > FAR_KM).astype(float)
    num = np.einsum("sf,fcd->scd", far, np.where(valid, v, 0.0))
    cnt = np.einsum("sf,fcd->scd", far, valid.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        x = v - np.where(cnt >= FAR_MIN, num / cnt, np.nan)
    s, n = window_sum(x, SCATTER_DAYS - 1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(n >= SCATTER_MIN, s / n, np.nan)
    m1 = trailing_mean(q, BASE_GAP + BASE_DAYS - 1, BASE_GAP, SIGMA_MIN)
    m2 = trailing_mean(q ** 2, BASE_GAP + BASE_DAYS - 1, BASE_GAP, SIGMA_MIN)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
        return np.where(sd > 0, (q - m1) / sd, np.nan)


def cell_gnss_features(anom: dict, lat, lon, cells, zsc=None) -> np.ndarray:
    """cells: list of (lat, lon) centres -> (C, D, len(GNSS_NAMES))."""
    d_all = anom[WINDOWS[0]][1].shape[-1]
    out = np.full((len(cells), d_all, len(GNSS_NAMES)), np.nan, dtype=np.float32)
    for i, (clat, clon) in enumerate(cells):
        k = np.where(haversine_km(clat, clon, lat, lon) <= P.STATION_RADIUS_KM)[0]
        if len(k) == 0:
            continue
        cols = []
        for w in WINDOWS:
            z = anom[w][1][k]                                             # k x 3 x D
            cols.append(_nanmax(np.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2), axis=0))
        for w in WINDOWS:
            cols.append(_nanmax(np.abs(anom[w][1][k][:, 2]), axis=0))
        a90 = anom[90][0][k]
        x = (lon[k] - clon) * KM_PER_DEG * np.cos(np.radians(clat))
        y = (lat[k] - clat) * KM_PER_DEG
        dil, shear = strain(a90[:, 0], a90[:, 1], x, y)
        cols += [np.log10(1 + dil * 1e3), np.log10(1 + shear * 1e3)]   # mm/km = microstrain; x1e3 -> nanostrain
        z90 = anom[90][1][k]
        cols.append(np.isfinite(np.sqrt(z90[:, 0] ** 2 + z90[:, 1] ** 2)).sum(axis=0).astype(float))
        for j in range(2):
            cols.append(_nanmax(zsc[k][:, j], axis=0) if zsc is not None else np.full(d_all, np.nan))
        out[i] = np.stack(cols, axis=-1)
    return out


def rival_features(cells, days: list[dt.date], m5: list[dict], emsc: list[dict]) -> np.ndarray:
    """(C, D, len(RIVAL_NAMES))."""
    nd = len(days)
    first = days[0]
    out = np.full((len(cells), nd, len(RIVAL_NAMES)), np.nan, dtype=np.float32)
    years = np.array([(d - RATE_START).days / 365.25 for d in days])
    m5_lat = np.array([e["lat"] for e in m5])
    m5_lon = np.array([e["lon"] for e in m5])
    m5_day = np.array([(e["time"].date() - first).days for e in m5])
    em_lat = np.array([e["lat"] for e in emsc])
    em_lon = np.array([e["lon"] for e in emsc])
    em_day = np.array([(e["time"].date() - first).days for e in emsc])
    em_since = np.array([(d - EMSC_START).days + 1 for d in days], dtype=float)
    for i, (clat, clon) in enumerate(cells):
        wgt = np.exp(-0.5 * (haversine_km(clat, clon, m5_lat, m5_lon) / RATE_SIGMA_KM) ** 2)
        before = wgt[m5_day < 0].sum()
        daily = np.bincount(m5_day[m5_day >= 0], weights=wgt[m5_day >= 0], minlength=nd)[:nd]
        k_t = before + np.cumsum(daily)
        out[i, :, 0] = np.log10(k_t / years + RATE_FLOOR)
        near = haversine_km(clat, clon, em_lat, em_lon) <= SMALL_RADIUS_KM
        dd = em_day[near]
        cnt_before = (dd < 0).sum()
        c = np.bincount(dd[dd >= 0], minlength=nd)[:nd].astype(float)
        s7, _ = window_sum(c, 6, 0)
        s30, _ = window_sum(c, 29, 0)
        cum = cnt_before + np.cumsum(c)
        out[i, :, 1] = np.log10(1 + s7)
        out[i, :, 2] = np.log10(1 + s30)
        out[i, :, 3] = np.log10(1 + cum / em_since * 30.0)
    return out


def read_emsc(path: Path) -> list[dict]:
    import csv
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            t = dt.datetime.fromisoformat(r["time"])
            if t.date() >= P.TEST_START:
                break                                     # sorted in time: nothing from the test years
            out.append({"time": t, "lat": float(r["latitude"]), "lon": float(r["longitude"]),
                        "mag": float(r["magnitude"])})
    return out


def gnss_cell_days(pos, step, lat, lon, cells, lsc=None):
    """The whole GNSS chain on cube arrays (pos S x D x 3, lsc S x D x 3 or None) -> (C, D, len(GNSS_NAMES))."""
    p = np.transpose(pos, (0, 2, 1))
    inc = increments(p, step)
    r = remove_common_mode(inc, lat, lon)
    anom = station_anomalies(r)
    zsc = scatter_z(np.transpose(lsc, (0, 2, 1)).astype(np.float64), lat, lon) if lsc is not None else None
    return cell_gnss_features(anom, lat, lon, cells, zsc)


def kept_stations(stations: list[str], drop: list[str]) -> np.ndarray:
    """Indices of the stations not in drop; an unknown code in drop is an error."""
    unknown = sorted(set(drop) - set(stations))
    if unknown:
        raise ValueError(f"not in the cube: {unknown}")
    return np.array([i for i, s in enumerate(stations) if s not in set(drop)])


def main(argv=None) -> int:
    from .labels import read_events

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--emsc", type=Path, default=Path("data/catalog/emsc_m3.csv"))
    ap.add_argument("--events", type=Path, default=Path("catalog/events_m5_usgs.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/features/features.npz"))
    ap.add_argument("--drop-stations", nargs="*", default=[], metavar="CODE",
                    help="GNSS stations left out of everything (cell features and every other station's common mode)")
    args = ap.parse_args(argv)
    if args.out.exists() and args.drop_stations:
        print(f"{args.out} exists: not overwritten", file=sys.stderr)
        return 2

    cube = np.load(args.cube)
    cube_days = [dt.date.fromisoformat(d) for d in cube["days"]]
    lab = np.load(args.labels / "labels.npz")
    issue_days = [dt.date.fromisoformat(d) for d in lab["days"]]
    import csv
    cells = list(csv.DictReader(open(args.labels / "cells.csv")))
    assert [c["cell"] for c in cells] == list(lab["cells"])
    centres = [(float(c["lat"]), float(c["lon"])) for c in cells]

    sc = np.load(args.scatter)
    assert list(sc["stations"]) == list(cube["stations"]) and list(sc["days"]) == list(cube["days"])
    k = kept_stations(list(cube["stations"]), args.drop_stations)
    g = gnss_cell_days(cube["pos"][k], cube["step"][k], cube["lat"][k], cube["lon"][k], centres, sc["lsc"][k])
    i0 = cube_days.index(issue_days[0])
    g = g[:, i0:i0 + len(issue_days)]
    m5 = [e for e in read_events(args.events) if e["time"].date() < P.TEST_START]
    emsc = read_emsc(args.emsc)
    rv = rival_features(centres, issue_days, m5, emsc)
    x = np.concatenate([g, rv], axis=-1)
    names = GNSS_NAMES + RIVAL_NAMES
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez_compressed(tmp, cells=lab["cells"], days=lab["days"], names=np.array(names), X=x)
    os.replace(tmp, args.out)
    cover = {n: round(float(np.isfinite(x[..., j]).mean()), 4) for j, n in enumerate(names)}
    params = {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in globals().items()
              if k.isupper() and isinstance(v, (int, float, tuple, dt.date))}
    prov = {"tool": "gnss_forecasting.features", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__}, "parameters": params,
            "inputs": {str(p): sha256(p) for p in (args.cube, args.scatter, args.labels / "labels.npz", args.emsc,
                                                  args.events)},
            "share_defined": cover, "dropped_stations": sorted(args.drop_stations),
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(cover, indent=1))
    return 0 if np.isfinite(x[..., 1]).any() else 1


if __name__ == "__main__":
    sys.exit(main())
