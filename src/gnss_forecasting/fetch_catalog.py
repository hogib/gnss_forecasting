"""Earthquake catalogue of the box from the EMSC event service (FDSN), small events included.

    uv run python -m gnss_forecasting.fetch_catalog data/catalog/emsc_m3.csv --start 2004-01-01 --end 2026-11-28

For the rivals of the forecast (counts of small events, ETAS). The events of the question (M >= 5) come from
catalog/events_m5_usgs.csv instead. EMSC keeps one solution per event from the contributing agencies (AFAD,
KOERI, ...); the column `author` says whose, `mag_type` which magnitude.

The request-splitting logic is vendored from forecasting_earthquakes_hopefully small_events.py at commit
02e01e5a3ee783a0b5f6b8007d7e486672136adf: a period whose answer is as long as the limit of one request is split
in two and asked again, so nothing is cut. Changed: the area is the box, not a circle around a station.

Downloading the test era (2016 on) is allowed; nothing in this repo computes on it before a freeze.

Writes OUT_CSV (time UTC, latitude, longitude, depth_km, magnitude, mag_type, author, event_id, place),
sorted in time, and OUT_CSV with the suffix .provenance.json (argv, parameters, commit, versions, every
request with the sha256 of its answer). Exits nonzero with no event.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .fetch_kenv import DEFAULT_BOX, git_commit

URL = "https://www.seismicportal.eu/fdsnws/event/1/query"
LIMIT = 5000
USER_AGENT = "gnss-forecasting-fetch/0.1"


def ask(start, end, args, log):
    """The events of [start, end) as a list of tables; splits the period when the answer is full."""
    lat0, lat1, lon0, lon1 = args.box
    q = dict(starttime=start.isoformat(), endtime=end.isoformat(), minlatitude=lat0, maxlatitude=lat1,
             minlongitude=lon0, maxlongitude=lon1, minmagnitude=args.min_mag, format="text", limit=LIMIT)
    url = URL + "?" + urllib.parse.urlencode(q)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read() if r.status == 200 else b""          # 204: no event
            break
        except urllib.error.URLError as error:
            if attempt == 4:
                raise
            print(f"  retry after: {error}", flush=True)
            time.sleep(10 * (attempt + 1))
    t = pd.read_csv(io.BytesIO(raw), sep="|") if raw.strip() else pd.DataFrame()
    log.append(dict(url=url, events=len(t), sha256=hashlib.sha256(raw).hexdigest()))
    print(f"{start:%Y-%m-%d} to {end:%Y-%m-%d}: {len(t)} events", flush=True)
    time.sleep(1)
    if len(t) < LIMIT:
        return [t] if len(t) else []
    middle = start + (end - start) / 2
    return ask(start, middle, args, log) + ask(middle, end, args, log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=dt.datetime.fromisoformat, required=True)
    ap.add_argument("--end", type=dt.datetime.fromisoformat, required=True)
    ap.add_argument("--min-mag", type=float, default=3.0)
    ap.add_argument("--box", type=float, nargs=4, default=DEFAULT_BOX, metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--chunk-days", type=int, default=30)
    args = ap.parse_args(argv)

    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    log, parts, a = [], [], args.start
    while a < args.end:
        b = min(a + dt.timedelta(days=args.chunk_days), args.end)
        parts += ask(a, b, args, log)
        a = b
    if not parts:
        print("no event in the catalogue for this request", file=sys.stderr)
        return 1
    t = pd.concat(parts, ignore_index=True)
    t.columns = [c.strip().strip("#") for c in t.columns]
    t = t.rename(columns={"Time": "time", "Latitude": "latitude", "Longitude": "longitude", "Depth/km": "depth_km",
                          "Magnitude": "magnitude", "MagType": "mag_type", "Author": "author", "EventID": "event_id",
                          "EventLocationName": "place"})
    t = t.drop_duplicates("event_id")
    t["time"] = pd.to_datetime(t["time"], utc=True, format="ISO8601").dt.tz_localize(None)
    t = t.sort_values("time")[["time", "latitude", "longitude", "depth_km", "magnitude", "mag_type", "author",
                               "event_id", "place"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    t.to_csv(tmp, index=False)
    os.replace(tmp, args.out)
    prov = dict(tool="gnss_forecasting.fetch_catalog", argv=sys.argv, started_utc=started,
                finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                parameters=dict(url=URL, box=list(args.box), min_mag=args.min_mag, start=args.start.isoformat(),
                                end=args.end.isoformat(), chunk_days=args.chunk_days, limit=LIMIT),
                vendored="ask() from forecasting_earthquakes_hopefully small_events.py at 02e01e5",
                commit=git_commit(), versions=dict(python=platform.python_version(), pandas=pd.__version__),
                events=len(t), first=str(t["time"].min()), last=str(t["time"].max()),
                output_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(), requests=log)
    pj = args.out.with_name(args.out.name.removesuffix(".csv") + ".provenance.json")
    ptmp = pj.with_name(pj.name + ".tmp")
    ptmp.write_text(json.dumps(prov, indent=1))
    os.replace(ptmp, pj)
    print(f"DONE | {len(t)} events, {t['time'].min()} to {t['time'].max()}, in {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
