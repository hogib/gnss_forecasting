"""Daily GNSS position cube of the box, development years plus a lookback, and the mask of known steps.

    uv run python -m gnss_forecasting.cube --gnss data/gnss --out data/cube/cube.npz

Reads every NGL tenv3 file in GNSS/tenv3 and NGL's step list GNSS/meta/steps.txt, for the days from
CUBE_START (a lookback for the trailing baselines) to the day before the test years. No day of the test years
is read.

Writes OUT (npz):
  stations  (S,)       station codes
  lat, lon  (S,)       degrees (first solution in the period)
  days      (D,)       ISO dates, CUBE_START .. TEST_START - 1 day
  pos       (S, D, 3)  east, north, up in mm (NGL e0+east, n0+north, u0+up), NaN where no solution
  step      (S, D)     bool: a step of NGL's list (type 1 equipment change, type 2 nearby earthquake) on that
                       day; the increment into that day and into the next one are not to be used
and OUT with .provenance.json (argv, parameters, commit, versions, input hashes). Exits nonzero when no
station has a solution.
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
from .labels import ngl_date

CUBE_START = dt.date(2007, 1, 1)


def read_tenv3(path: Path, first: dt.date, end: dt.date, day_index: dict):
    """(lat, lon, rows) with rows = [(day index, e, n, u in mm)] for first <= day < end."""
    rows, lat, lon = [], None, None
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) < 22 or p[0] == "site":
                continue
            d = ngl_date(p[1])
            if not (first <= d < end):
                continue
            e = (float(p[7]) + float(p[8])) * 1000.0
            n = (float(p[9]) + float(p[10])) * 1000.0
            u = (float(p[11]) + float(p[12])) * 1000.0
            rows.append((day_index[d], e, n, u))
            if lat is None:
                lat, lon = float(p[20]), (float(p[21]) + 180.0) % 360.0 - 180.0
    return lat, lon, rows


def read_steps(path: Path) -> dict[str, list[dt.date]]:
    out: dict[str, list[dt.date]] = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) < 3 or p[2] not in ("1", "2"):
                continue
            try:
                out.setdefault(p[0], []).append(ngl_date(p[1]))
            except (KeyError, ValueError):
                continue
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gnss", type=Path, default=Path("data/gnss"))
    ap.add_argument("--out", type=Path, default=Path("data/cube/cube.npz"))
    args = ap.parse_args(argv)

    days = [CUBE_START + dt.timedelta(days=i) for i in range((P.TEST_START - CUBE_START).days)]
    day_index = {d: i for i, d in enumerate(days)}
    steps = read_steps(args.gnss / "meta" / "steps.txt")
    files = sorted((args.gnss / "tenv3").glob("*.tenv3"))
    names, lats, lons, blocks, stepm = [], [], [], [], []
    for f in files:
        lat, lon, rows = read_tenv3(f, CUBE_START, P.TEST_START, day_index)
        if not rows:
            continue
        x = np.full((len(days), 3), np.nan)
        r = np.array(rows)
        x[r[:, 0].astype(int)] = r[:, 1:]
        s = np.zeros(len(days), dtype=bool)
        for d in steps.get(f.stem, []):
            if d in day_index:
                s[day_index[d]] = True
        names.append(f.stem)
        lats.append(lat)
        lons.append(lon)
        blocks.append(x)
        stepm.append(s)
    if not names:
        print("no station has a solution in the period", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez_compressed(tmp, stations=np.array(names), lat=np.array(lats), lon=np.array(lons),
                        days=np.array([d.isoformat() for d in days]), pos=np.stack(blocks).astype(np.float64),
                        step=np.stack(stepm))
    os.replace(tmp, args.out)
    prov = {"tool": "gnss_forecasting.cube", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "parameters": {"cube_start": CUBE_START.isoformat(), "end_excluded": P.TEST_START.isoformat()},
            "inputs": {"steps.txt": sha256(args.gnss / "meta" / "steps.txt"),
                       "tenv3_manifest.csv": sha256(args.gnss / "tenv3_manifest.csv")},
            "stations": len(names), "days": len(days),
            "station_days": int(np.isfinite(np.stack(blocks)[:, :, 0]).sum()),
            "steps_in_period": int(np.stack(stepm).sum()),
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k: prov[k] for k in ("stations", "days", "station_days", "steps_in_period")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
