"""Grid cells and labels of the forecast question (see protocol.py), development years only.

    uv run python -m gnss_forecasting.labels --gnss data/gnss --events catalog/events_m5_usgs.csv --out data/labels

Writes
  OUT/cells.csv          cell, row, col, lat, lon (centre), n_stations (within STATION_RADIUS_KM with at least
                         MIN_STATION_DAYS daily solutions in the development years), nearest_km
  OUT/events.csv         the M >= 5 events before the test years, with mainshock flag and cell ("" outside
                         every kept cell)
  OUT/labels.npz         days (issue days, ISO), split (train / val / purged per day), cells (cell ids),
                         y_all and y_main (int8, cells x days; -1 on purged days)
  OUT/provenance.json    argv, parameters, commit, versions, input hashes, counts

Station days are read from the NGL tenv3 files (only the date column, only development years). No event and no
GNSS day from the test years is used. Exits nonzero when no positive label is written.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from . import protocol as P
from .fetch_kenv import git_commit, sha256

MONTHS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}


def ngl_date(s: str) -> dt.date:
    """NGL YYMMMDD, e.g. 15OCT31."""
    yy, mon, dd = int(s[:2]), MONTHS[s[2:5]], int(s[5:7])
    return dt.date(2000 + yy if yy < 80 else 1900 + yy, mon, dd)


def station_dev_days(path: Path) -> tuple[float, float, int]:
    """lat, lon, number of daily solutions in [DEV_START, TEST_START)."""
    n, lat, lon = 0, None, None
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) < 22 or p[0] == "site":
                continue
            d = ngl_date(p[1])
            if P.DEV_START <= d < P.TEST_START:
                n += 1
                if lat is None:
                    lat, lon = float(p[20]), float(p[21])
    return (lat if lat is not None else np.nan), ((lon + 180) % 360 - 180 if lon is not None else np.nan), n


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * P.EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def grid():
    lat0, lat1, lon0, lon1 = P.BOX
    nr, nc = round((lat1 - lat0) / P.CELL_DEG), round((lon1 - lon0) / P.CELL_DEG)
    return [(r, c, lat0 + (r + 0.5) * P.CELL_DEG, lon0 + (c + 0.5) * P.CELL_DEG) for r in range(nr) for c in range(nc)]


def cell_of(lat: float, lon: float) -> tuple[int, int] | None:
    lat0, lat1, lon0, lon1 = P.BOX
    if not (lat0 <= lat < lat1 and lon0 <= lon < lon1):
        return None
    return int((lat - lat0) // P.CELL_DEG), int((lon - lon0) // P.CELL_DEG)


def read_events(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            t = dt.datetime.fromisoformat(r["time"])
            out.append({"id": r["id"], "time": t, "mag": float(r["magnitude"]), "lat": float(r["latitude"]),
                        "lon": float(r["longitude"])})
    out.sort(key=lambda e: e["time"])
    return out


def mainshock_flags(events: list[dict]) -> list[bool]:
    """True unless the event falls inside the Gardner-Knopoff window (protocol.gk_window) of an earlier event of
    the list with M >= MIN_MAG that is at least as large."""
    flags = []
    for i, e in enumerate(events):
        main = True
        for o in events[:i]:
            if o["mag"] < P.MIN_MAG or o["mag"] < e["mag"]:
                continue
            km, days = P.gk_window(o["mag"])
            if not (dt.timedelta(0) < e["time"] - o["time"] <= dt.timedelta(days=days)):
                continue
            if haversine_km(e["lat"], e["lon"], o["lat"], o["lon"]) <= km:
                main = False
                break
        flags.append(main)
    return flags


def label_arrays(events, flags, cell_index: dict, days: list[dt.date]):
    """y_all, y_main (cells x days, int8): 1 when an event of the cell falls in [d+1, d+1+HORIZON)."""
    y_all = np.zeros((len(cell_index), len(days)), dtype=np.int8)
    y_main = np.zeros_like(y_all)
    first = days[0]
    for e, main in zip(events, flags):
        if e["mag"] < P.MIN_MAG:
            continue
        rc = cell_of(e["lat"], e["lon"])
        if rc not in cell_index:
            continue
        k = cell_index[rc]
        ed = e["time"].date()
        # issue days d with d+1 <= ed <= d+HORIZON, i.e. ed-HORIZON <= d <= ed-1
        lo = (ed - dt.timedelta(days=P.HORIZON_DAYS) - first).days
        hi = (ed - dt.timedelta(days=1) - first).days
        lo, hi = max(lo, 0), min(hi, len(days) - 1)
        if hi >= lo:
            y_all[k, lo:hi + 1] = 1
            if main:
                y_main[k, lo:hi + 1] = 1
    return y_all, y_main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gnss", type=Path, default=Path("data/gnss"))
    ap.add_argument("--events", type=Path, default=Path("catalog/events_m5_usgs.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/labels"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    stations = []
    for f in sorted((args.gnss / "tenv3").glob("*.tenv3")):
        lat, lon, n = station_dev_days(f)
        if n >= P.MIN_STATION_DAYS:
            stations.append((f.stem, lat, lon, n))
    if not stations:
        print("no station with enough development-year days", file=sys.stderr)
        return 1
    slat = np.array([s[1] for s in stations])
    slon = np.array([s[2] for s in stations])

    cells, cell_index = [], {}
    for r, c, lat, lon in grid():
        d = haversine_km(lat, lon, slat, slon)
        n = int((d <= P.STATION_RADIUS_KM).sum())
        if n:
            cell_index[(r, c)] = len(cells)
            cells.append({"cell": f"r{r:02d}c{c:02d}", "row": r, "col": c, "lat": lat, "lon": lon, "n_stations": n,
                          "nearest_km": round(float(d.min()), 1)})

    events = [e for e in read_events(args.events) if e["time"].date() < P.TEST_START]
    flags = mainshock_flags(events)
    days = [P.DEV_START + dt.timedelta(days=i) for i in range((P.TEST_START - P.DEV_START).days)]
    split = np.array([P.split_of(d) for d in days])
    y_all, y_main = label_arrays(events, flags, cell_index, days)
    purged = split == "purged"
    y_all[:, purged] = -1
    y_main[:, purged] = -1

    with open(args.out / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cells[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(cells)
    with open(args.out / "events.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "time", "magnitude", "latitude", "longitude", "mainshock", "cell"])
        for e, m in zip(events, flags):
            if e["time"].date() < P.DEV_START - dt.timedelta(days=round(P.gk_window(8.0)[1])):
                continue
            rc = cell_of(e["lat"], e["lon"])
            w.writerow([e["id"], e["time"].isoformat(), e["mag"], e["lat"], e["lon"], int(m),
                        cells[cell_index[rc]]["cell"] if rc in cell_index else ""])
    tmp = args.out / "labels.tmp.npz"
    np.savez_compressed(tmp, days=np.array([d.isoformat() for d in days]), split=split,
                        cells=np.array([c["cell"] for c in cells]), y_all=y_all, y_main=y_main)
    os.replace(tmp, args.out / "labels.npz")

    counts = {}
    for part in ("train", "val"):
        m = split == part
        for name, y in (("all", y_all), ("main", y_main)):
            yy = y[:, m]
            counts[f"{part}_{name}"] = {"cell_days": int(yy.size), "positive_cell_days": int((yy == 1).sum()),
                                         "rate": round(float((yy == 1).mean()), 5)}
    in_cells = [(e, m) for e, m in zip(events, flags) if e["time"].date() >= P.DEV_START
                and cell_of(e["lat"], e["lon"]) in cell_index]
    counts["events_in_kept_cells"] = {"all": len(in_cells), "main": sum(m for _, m in in_cells)}
    counts["events_in_box_dev"] = sum(1 for e in events if e["time"].date() >= P.DEV_START
                                      and cell_of(e["lat"], e["lon"]) is not None)
    prov = {"tool": "gnss_forecasting.labels", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "parameters": {k: (str(v) if isinstance(v, dt.date) else v) for k, v in vars(P).items()
                           if k.isupper()},
            "inputs": {"events": {"path": str(args.events), "sha256": sha256(args.events)},
                       "tenv3_manifest": {"sha256": sha256(args.gnss / "tenv3_manifest.csv")}
                       if (args.gnss / "tenv3_manifest.csv").exists() else None},
            "stations_used": len(stations), "cells": len(cells), "counts": counts,
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (args.out / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({"stations_used": len(stations), "cells": len(cells), **counts}, indent=1))
    return 0 if (y_main == 1).any() else 1


if __name__ == "__main__":
    sys.exit(main())
