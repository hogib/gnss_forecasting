"""Daily sub-daily scatter of the NGL 5-minute positions, on the stations and days of the cube.

    uv run python -m gnss_forecasting.scatter --kenv data/gnss/kenv --cube data/cube/cube.npz \
        --out data/cube/scatter.npz --jobs 6

For every station and day: log10 of the robust standard deviation (1.4826 x median absolute deviation, mm) of
the 5-minute east, north and up deviations from the day's mean (NGL columns e-mean, n-mean, v-mean), when the
day has at least MIN_EPOCHS epochs; NaN otherwise. Only the cube's days are read (none of the test years).

Writes OUT (npz): stations, days (as in the cube), lsc (S x D x 3, float32) and OUT with .provenance.json.
Exits nonzero when no station-day has a value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import platform
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import protocol as P
from .fetch_kenv import git_commit, sha256

MIN_EPOCHS = 200


def day_scatter(text: bytes) -> tuple[dt.date, np.ndarray] | None:
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 14 or p[0] == b"site":
            continue
        rows.append((int(p[3]), int(p[4]), int(p[5]), float(p[11]), float(p[12]), float(p[13])))
    if len(rows) < MIN_EPOCHS:
        return None
    a = np.array(rows)
    day = dt.date(int(a[0, 0]), int(a[0, 1]), int(a[0, 2]))
    x = a[:, 3:] * 1000.0
    mad = np.median(np.abs(x - np.median(x, axis=0)), axis=0)
    with np.errstate(divide="ignore"):
        return day, np.log10(1.4826 * mad)


def one_station(job):
    sta, kenv_dir, first, end = job
    out = {}
    folder = Path(kenv_dir) / sta
    for year in range(first.year, end.year + 1):
        f = folder / f"{sta}.{year}.kenv.zip"
        if not f.exists():
            continue
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                raw = z.read(name)
                text = gzip.decompress(raw) if name.endswith(".gz") else raw
                r = day_scatter(text)
                if r and first <= r[0] < end:
                    out[r[0]] = r[1]
    return sta, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kenv", type=Path, default=Path("data/gnss/kenv"))
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--out", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv)
    cube = np.load(args.cube)
    days = [dt.date.fromisoformat(d) for d in cube["days"]]
    assert days[-1] < P.TEST_START
    idx = {d: i for i, d in enumerate(days)}
    stations = list(cube["stations"])
    lsc = np.full((len(stations), len(days), 3), np.nan, dtype=np.float32)
    jobs = [(s, str(args.kenv), days[0], days[-1] + dt.timedelta(days=1)) for s in stations]
    with ProcessPoolExecutor(args.jobs) as ex:
        for k, (sta, out) in enumerate(ex.map(one_station, jobs), 1):
            i = stations.index(sta)
            for d, v in out.items():
                lsc[i, idx[d]] = v
            print(f"[{k}/{len(stations)}] {sta}: {len(out)} days", flush=True)
    n = int(np.isfinite(lsc[..., 0]).sum())
    if n == 0:
        print("no station-day with a value", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez_compressed(tmp, stations=cube["stations"], days=cube["days"], lsc=lsc)
    os.replace(tmp, args.out)
    prov = {"tool": "gnss_forecasting.scatter", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
            "parameters": {"min_epochs": MIN_EPOCHS},
            "inputs": {"cube": sha256(args.cube), "kenv_manifest.csv": sha256(args.kenv.parent / "kenv_manifest.csv")},
            "station_days": n, "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({"station_days": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
