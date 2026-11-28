"""KOERI (network KO) vertical broadband, fetched day by day and turned into 1 Hz band envelopes on the fly.

    uv run python -u -m gnss_forecasting.ko_envelopes --out /mnt/port/broadband/ko_env \
        --start 2009-01-01 --end 2016-01-01 --workers 4 --log logs/ko_envelopes.log

The raw waveform is never written to disk. For every station of KO inside the box and every day on which the
station's metadata lists a vertical broadband channel (BHZ preferred, else HHZ), the day is requested from
the KOERI FDSN dataselect service with PAD seconds on both sides, and turned into

  OUT/<STA>/<YYYY>/<YYYY-MM-DD>.npy   float16 (bands, 86400): log10 of the root mean square of the band-passed
                                      vertical in every second of the day (UTC), in counts. NaN where a sample
                                      of the second is missing; -inf where the RMS is exactly 0 (flat signal).
  OUT/index.csv                       one row per station-day tried: status (ok / nodata / error), channel,
                                      location, sampling rate, coverage (share of seconds with a value in the
                                      lowest band), gaps, bytes downloaded, note
  OUT/meta/ko_channels.txt            the KOERI station service at channel level (text), as used for planning
  OUT/meta/stationxml/KO.<STA>.xml    full response metadata, so that counts can be turned into ground motion
  OUT/provenance.json                 argv, parameters, commit, versions, input hashes; complete=true at the end

The band filtering (`pieces`, `_block`) is vendored from
forecasting_earthquakes_hopefully/src/forecasting_earthquakes_hopefully/envelopes.py at commit
f81fe6f777cdbf7463bae61bb57a5da9c37ee7ad (https://github.com/hogib/forecasting_earthquakes_hopefully), with the
same BANDS, FILTER_ORDER, GAP_FILL and MIN_PIECE, so the products match that repo's. Changes: the day is
filtered with PAD seconds of the neighbouring days fetched alongside it, instead of from multi-day files, and
the result is stored as log10 in float16 (about 0.86 MB per station-day instead of 1.7 MB).

Stations listed in catalog/held_out_stations.txt are never requested. The response is not removed.
Resumable: station-days already in the index as ok or nodata are skipped; errors are tried again. Exits
nonzero when the index holds no ok day.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

KOERI = "http://eida.koeri.boun.edu.tr/fdsnws"
USER_AGENT = "gnss-forecasting-fetch/0.1"
BOX = (35.5, 42.5, 25.5, 45.0)          # lat0, lat1, lon0, lon1: the GNSS box
CHANNELS = ("BHZ", "HHZ")               # in order of preference
HELD_OUT = Path(__file__).resolve().parents[2] / "catalog" / "held_out_stations.txt"

# --- vendored from forecasting_earthquakes_hopefully envelopes.py (f81fe6f), unchanged -------------------
BANDS = [(0.1, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0)]   # Hz
FILTER_ORDER = 4
GAP_FILL = 2.0       # s
MIN_PIECE = 60.0     # s, six periods of the lowest frequency
DAY = 86400
PAD = 600            # s of signal on each side, 60 periods of the lowest frequency


def pieces(mask):
    """(start, end) of every run of True."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def _block(x, fs, n_fs):
    x = x.astype(np.float64)
    valid = np.isfinite(x)
    for a, b in pieces(~valid):                       # short gaps inside the data: linear interpolation
        if a > 0 and b < len(x) and (b - a) < GAP_FILL * fs:
            x[a:b] = np.interp(np.arange(a, b), [a - 1, b], [x[a - 1], x[b]])
    valid = np.isfinite(x)
    runs = [(a, b) for a, b in pieces(valid) if (b - a) >= MIN_PIECE * fs]
    out = np.full((len(BANDS), len(x) // n_fs), np.nan, dtype=np.float32)
    for k, (lo, hi) in enumerate(BANDS):
        if hi > 0.45 * fs:
            continue
        sos = butter(FILTER_ORDER, [lo, hi], btype="bandpass", fs=fs, output="sos")
        y = np.full(len(x), np.nan)
        for a, b in runs:
            y[a:b] = sosfiltfilt(sos, detrend(x[a:b] - x[a:b].mean(), type="linear"))
        with np.errstate(invalid="ignore"):
            out[k] = np.sqrt((y.reshape(-1, n_fs) ** 2).mean(axis=1))      # NaN when a sample of the second is missing
    return out
# --- end of vendored code ---------------------------------------------------------------------------------


INDEX_FIELDS = ["sta", "date", "status", "channel", "location", "fs", "coverage", "gaps", "bytes", "note"]


class NoData(Exception):
    pass


def http_get(url: str, retries: int = 6, timeout: float = 300.0) -> bytes:
    """GET with retries. Raises NoData on 204/404."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    err = ""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status == 204:
                    raise NoData()
                return r.read()
        except NoData:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                raise NoData()
            err = f"HTTP {e.code}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(min(120, 3 * 2**attempt))
    raise RuntimeError(f"failed after {retries} attempts ({err})")


def parse_iso(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.rstrip("Z").split(".")[0]) if s else dt.datetime(2100, 1, 1)


def read_epochs(path: Path) -> dict[str, list[tuple[str, str, dt.datetime, dt.datetime]]]:
    """station -> [(channel, location, start, end)] for the vertical broadband channels."""
    out: dict[str, list] = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("|")
        net, sta, loc, cha = p[0], p[1], p[2], p[3]
        if net != "KO" or cha not in CHANNELS:
            continue
        lat, lon = float(p[4]), float(p[5])
        if not (BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3]):
            continue
        out.setdefault(sta, []).append((cha, loc, parse_iso(p[15]), parse_iso(p[16])))
    return out


def candidates(epochs, day: dt.date) -> list[tuple[str, str]]:
    """(channel, location) whose epoch overlaps the day, BHZ first, without repeats."""
    t0 = dt.datetime.combine(day, dt.time())
    t1 = t0 + dt.timedelta(days=1)
    found = {(c, l) for c, l, a, b in epochs if a < t1 and b > t0}
    return sorted(found, key=lambda cl: (CHANNELS.index(cl[0]), cl[1]))


def shard_stations(stations, shard: str) -> list[str]:
    """The stations of shard 'K/N': every N-th of the sorted codes, starting at the K-th (0-based)."""
    k, n = (int(v) for v in shard.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"shard {shard}: need 0 <= K < N")
    return [s for i, s in enumerate(sorted(stations)) if i % n == k]


def day_envelope(raw: bytes, cha: str, loc: str, day: dt.date):
    """log10 band RMS (float16, bands x 86400), sampling rate, coverage, gaps."""
    from obspy import UTCDateTime, read

    st = read(io.BytesIO(raw))
    tr_list = [tr for tr in st if tr.stats.channel == cha and tr.stats.location == loc]
    if not tr_list:
        raise NoData()
    rates = {tr.stats.sampling_rate for tr in tr_list}
    if len(rates) != 1:
        raise ValueError(f"several sampling rates {sorted(rates)}")
    fs = rates.pop()
    n_fs = int(round(fs))
    if abs(fs - n_fs) > 1e-6:
        raise ValueError(f"sampling rate {fs} Hz is not whole")
    start = UTCDateTime(day.year, day.month, day.day) - PAD
    n = (DAY + 2 * PAD) * n_fs
    x = np.full(n, np.nan, dtype=np.float64)
    for tr in tr_list:
        i = int(round((tr.stats.starttime - start) * fs))
        lo, hi = max(i, 0), min(i + tr.stats.npts, n)
        if hi > lo:
            x[lo:hi] = tr.data[lo - i:hi - i]
    core = x[PAD * n_fs:(PAD + DAY) * n_fs]
    gaps = sum(1 for a, b in pieces(~np.isfinite(core)) if a > 0 and b < len(core) and (b - a) >= GAP_FILL * fs)
    env = _block(x, fs, n_fs)[:, PAD:PAD + DAY]
    coverage = float(np.isfinite(env[0]).mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(env).astype(np.float16)
    return out, fs, coverage, gaps


def one_job(job) -> dict:
    sta, day, cands, out_root = job
    row = {"sta": sta, "date": day.isoformat(), "status": "nodata", "channel": "", "location": "", "fs": "",
           "coverage": "", "gaps": "", "bytes": 0, "note": ""}
    t0 = (dt.datetime.combine(day, dt.time()) - dt.timedelta(seconds=PAD)).strftime("%Y-%m-%dT%H:%M:%S")
    t1 = (dt.datetime.combine(day, dt.time()) + dt.timedelta(days=1, seconds=PAD)).strftime("%Y-%m-%dT%H:%M:%S")
    try:
        for cha, loc in cands:
            q = urllib.parse.urlencode({"network": "KO", "station": sta, "location": loc or "--", "channel": cha,
                                        "starttime": t0, "endtime": t1})
            try:
                raw = http_get(f"{KOERI}/dataselect/1/query?{q}")
            except NoData:
                continue
            row["bytes"] += len(raw)
            try:
                env, fs, cov, gaps = day_envelope(raw, cha, loc, day)
            except NoData:
                continue
            dest = Path(out_root) / sta / f"{day.year}" / f"{day.isoformat()}.npy"
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            with open(part, "wb") as f:
                np.save(f, env)
            os.replace(part, dest)
            row.update(status="ok", channel=cha, location=loc, fs=fs, coverage=f"{cov:.4f}", gaps=gaps)
            return row
        return row
    except Exception as e:
        row.update(status="error", note=f"{type(e).__name__}: {e}"[:300])
        return row


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    here = Path(__file__).resolve().parent
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if d else "")
    except Exception:
        return "unknown"


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default="2009-01-01", help="first day")
    ap.add_argument("--end", default="2016-01-01", help="day after the last")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stations", nargs="*", help="only these station codes")
    ap.add_argument("--shard", default="0/1", help="K/N: only every N-th station of the sorted list, from the "
                                                   "K-th (0-based), to split the work between machines")
    ap.add_argument("--log", type=Path, default=Path("logs/ko_envelopes.log"))
    ap.add_argument("--min-free-gb", type=float, default=20.0, help="stop submitting below this much free space")
    ap.add_argument("--limit", type=int, help="stop after this many station-days (trials)")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "a", buffering=1)

    def log(msg):
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    out = args.out
    meta = out / "meta"
    (meta / "stationxml").mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    first, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    if end > dt.date(2016, 1, 1):
        log("refusing: days from 2016 on are the test era, untouched until the user declares a freeze")
        return 2
    held = set(HELD_OUT.read_text().split())
    log(f"start argv={sys.argv} out={out} days {first}..{end} (end excluded) workers={args.workers}")

    chan_file = meta / "ko_channels.txt"
    q = urllib.parse.urlencode({"network": "KO", "channel": ",".join(CHANNELS), "level": "channel", "format": "text",
                                "starttime": f"{first}T00:00:00", "endtime": f"{end}T00:00:00",
                                "minlatitude": BOX[0], "maxlatitude": BOX[1], "minlongitude": BOX[2],
                                "maxlongitude": BOX[3]})
    chan_file.write_bytes(http_get(f"{KOERI}/station/1/query?{q}"))
    epochs = read_epochs(chan_file)
    skipped = sorted(s for s in epochs if s in held)
    epochs = {s: e for s, e in epochs.items() if s not in held}
    if args.stations:
        epochs = {s: e for s, e in epochs.items() if s in set(args.stations)}
    epochs = {s: epochs[s] for s in shard_stations(epochs, args.shard)}
    log(f"{len(epochs)} KO stations with BHZ/HHZ in the box (shard {args.shard}); "
        f"held out and never requested: {skipped}")

    for sta in sorted(epochs):
        dest = meta / "stationxml" / f"KO.{sta}.xml"
        if dest.exists():
            continue
        q = urllib.parse.urlencode({"network": "KO", "station": sta, "level": "response",
                                    "starttime": f"{first}T00:00:00", "endtime": f"{end}T00:00:00"})
        try:
            dest.write_bytes(http_get(f"{KOERI}/station/1/query?{q}"))
        except Exception as e:
            log(f"stationxml {sta}: {type(e).__name__}: {e}")

    index = out / "index.csv"
    done = set()
    if index.exists():
        with open(index) as f:
            for r in csv.DictReader(f):
                if r["status"] in ("ok", "nodata"):
                    done.add((r["sta"], r["date"]))
    jobs = []
    day = first
    while day < end:
        for sta in sorted(epochs):
            if (sta, day.isoformat()) in done:
                continue
            c = candidates(epochs[sta], day)
            if c:
                jobs.append((sta, day, c, str(out)))
        day += dt.timedelta(days=1)
    if args.limit:
        jobs = jobs[:args.limit]
    log(f"{len(jobs)} station-days to try ({len(done)} already done)")

    prov = {
        "tool": "gnss_forecasting.ko_envelopes", "argv": sys.argv,
        "parameters": {"start": str(first), "end": str(end), "workers": args.workers, "stations": args.stations,
                       "shard": args.shard, "shard_stations": sorted(epochs),
                       "box": BOX, "channels": CHANNELS, "bands_hz": BANDS, "filter_order": FILTER_ORDER,
                       "gap_fill_s": GAP_FILL, "min_piece_s": MIN_PIECE, "pad_s": PAD, "storage": "log10 float16"},
        "source": {"dataselect": f"{KOERI}/dataselect/1/query", "station": f"{KOERI}/station/1/query"},
        "vendored": "pieces/_block from forecasting_earthquakes_hopefully envelopes.py at f81fe6f",
        "commit": git_commit(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": __import__("scipy").__version__, "obspy": __import__("obspy").__version__},
        "inputs": {"ko_channels.txt": sha256(chan_file), "held_out_stations.txt": sha256(HELD_OUT)},
        "held_out_skipped": skipped, "started_utc": started, "complete": False,
    }
    write_json(out / "provenance.json", prov)

    new_index = not index.exists()
    idx = open(index, "a", newline="", buffering=1)
    w = csv.DictWriter(idx, fieldnames=INDEX_FIELDS)
    if new_index:
        w.writeheader()
    counts = {"ok": 0, "nodata": 0, "error": 0}
    t0, nbytes, stopped = time.time(), 0, False
    it = iter(jobs)
    with ProcessPoolExecutor(args.workers) as ex:
        running = set()
        for _ in range(args.workers * 2):
            j = next(it, None)
            if j:
                running.add(ex.submit(one_job, j))
        i = 0
        while running:
            fin, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in fin:
                r = fut.result()
                w.writerow(r)
                counts[r["status"]] += 1
                nbytes += r["bytes"]
                i += 1
                if r["status"] == "error":
                    log(f"error {r['sta']} {r['date']}: {r['note']}")
                if i % 100 == 0 or i == len(jobs):
                    el = time.time() - t0
                    log(f"[{i}/{len(jobs)}] ok {counts['ok']} nodata {counts['nodata']} error {counts['error']} "
                        f"downloaded {nbytes / 1e9:.2f} GB ({nbytes / 1e6 / el:.2f} MB/s) "
                        f"last {r['sta']} {r['date']} ETA {el / i * (len(jobs) - i) / 3600:.1f} h")
                if not stopped and shutil.disk_usage(out).free < args.min_free_gb * 1e9:
                    stopped = True
                    log(f"free space below {args.min_free_gb} GB: no new work submitted")
                j = None if stopped else next(it, None)
                if j:
                    running.add(ex.submit(one_job, j))
    idx.close()

    total_ok = 0
    with open(index) as f:
        total_ok = sum(1 for r in csv.DictReader(f) if r["status"] == "ok")
    prov.update(finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                this_run=counts, downloaded_bytes=nbytes, ok_days_in_index=total_ok, index_sha256=sha256(index),
                complete=(counts["error"] == 0 and not stopped and not args.limit))
    write_json(out / "provenance.json", prov)
    log(f"done: {counts}; {total_ok} ok station-days in the index; complete={prov['complete']}")
    return 0 if total_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
