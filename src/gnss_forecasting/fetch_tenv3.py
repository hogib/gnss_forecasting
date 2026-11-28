"""Fetch NGL daily GNSS positions (IGS20 tenv3) and the step list for the stations of a lat/lon box.

    uv run python -m gnss_forecasting.fetch_tenv3 --out data/gnss --log logs/fetch_tenv3.log

Source: Nevada Geodetic Laboratory.
  {out}/tenv3/{STA}.tenv3      https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{STA}.tenv3
  {out}/meta/steps.txt         https://geodesy.unr.edu/NGLStationPages/steps.txt (equipment changes,
                               type 1; nearby catalogued earthquakes, type 2)
  {out}/meta/DataHoldings.txt  station list; stations in the box are those of fetch_kenv
  {out}/tenv3_manifest.csv     sta, status (fetched / kept / missing), bytes, sha256, first and last line date
  {out}/tenv3_provenance.json  argv, parameters, commit, versions, input hashes; complete=true at the end

The URLs are the ones the sibling gnssdl repo uses (src/gnssdl/ngl.py at 74e3152). Each file goes to a .part
name and is renamed once it has at least one data line. Files already present are kept unless --refresh.
Exits nonzero when no file is on disk afterwards.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .fetch_kenv import BASE, DEFAULT_BOX, HOLDINGS_URL, get, git_commit, sha256, stations_in_box

STEPS_URL = f"{BASE}/NGLStationPages/steps.txt"
TENV3_URL = f"{BASE}/gps_timeseries/IGS20/tenv3/IGS20/{{sta}}.tenv3"


def data_lines(path: Path) -> tuple[int, str, str]:
    """Number of data lines and the first and last date (YYMMMDD as written by NGL)."""
    n, first, last = 0, "", ""
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) < 3 or p[0] == "site":
                continue
            n += 1
            first = first or p[1]
            last = p[1]
    return n, first, last


def fetch_one(sta: str, root: Path, refresh: bool) -> dict:
    dest = root / "tenv3" / f"{sta}.tenv3"
    if dest.exists() and not refresh and data_lines(dest)[0] > 0:
        status = "kept"
    else:
        body = get(TENV3_URL.format(sta=sta))
        if body is None:
            return {"sta": sta, "status": "missing", "bytes": 0, "sha256": "", "lines": 0, "first": "", "last": ""}
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(body)
        if data_lines(part)[0] == 0:
            part.unlink()
            return {"sta": sta, "status": "empty", "bytes": len(body), "sha256": "", "lines": 0, "first": "",
                    "last": ""}
        os.replace(part, dest)
        status = "fetched"
    n, first, last = data_lines(dest)
    return {"sta": sta, "status": status, "bytes": dest.stat().st_size, "sha256": sha256(dest), "lines": n,
            "first": first, "last": last}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/gnss"))
    ap.add_argument("--log", type=Path, default=Path("logs/fetch_tenv3.log"))
    ap.add_argument("--box", type=float, nargs=4, default=DEFAULT_BOX, metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "a", buffering=1)

    def log(msg):
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    root = args.out
    (root / "meta").mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    log(f"start argv={sys.argv} out={root} box={args.box}")
    inputs = {}
    for name, url in (("DataHoldings.txt", HOLDINGS_URL), ("steps.txt", STEPS_URL)):
        body = get(url)
        if body is None:
            log(f"{name} not found at {url}")
            return 2
        (root / "meta" / name).write_bytes(body)
        inputs[name] = {"sha256": sha256(root / "meta" / name), "bytes": len(body), "url": url}
    stations = stations_in_box(root / "meta" / "DataHoldings.txt", tuple(args.box))
    log(f"{len(stations)} stations in box")

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_one, s["sta"], root, args.refresh) for s in stations]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            if i % 25 == 0 or i == len(futs) or r["status"] not in ("fetched", "kept"):
                log(f"[{i}/{len(futs)}] {r['status']:8s} {r['sta']} {r['lines']} days "
                    f"{r['first']}..{r['last']} ({time.time() - t0:.0f} s)")
    rows.sort(key=lambda r: r["sta"])
    man = root / "tenv3_manifest.csv"
    tmp = man.with_name(man.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sta", "status", "bytes", "sha256", "lines", "first", "last"])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, man)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    on_disk = counts.get("fetched", 0) + counts.get("kept", 0)
    prov = {"tool": "gnss_forecasting.fetch_tenv3", "argv": sys.argv,
            "parameters": {"out": str(root), "box": list(args.box), "workers": args.workers, "refresh": args.refresh},
            "source": {"tenv3_url": TENV3_URL, "gnssdl_reference": "src/gnssdl/ngl.py at 74e3152"},
            "commit": git_commit(), "versions": {"python": platform.python_version()}, "inputs": inputs,
            "started_utc": started, "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "stations_in_box": len(stations), "status_counts": counts,
            "manifest": {"path": str(man.relative_to(root)), "sha256": sha256(man)},
            "complete": on_disk > 0 and on_disk + counts.get("missing", 0) == len(stations)}
    pj = root / "tenv3_provenance.json"
    ptmp = pj.with_name(pj.name + ".tmp")
    ptmp.write_text(json.dumps(prov, indent=2))
    os.replace(ptmp, pj)
    log(f"done: {counts}; {on_disk}/{len(stations)} on disk; complete={prov['complete']}")
    return 0 if on_disk > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
