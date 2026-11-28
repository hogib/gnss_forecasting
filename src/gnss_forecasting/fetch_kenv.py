"""Fetch NGL 5-minute final kinematic GNSS positions (IGS20 kenv) for a lat/lon box.

Source: Nevada Geodetic Laboratory, one zip per station-year at
    https://geodesy.unr.edu/gps_timeseries/IGS20/kenv/{STA}/{STA}.{YYYY}.kenv.zip
Each zip holds one gzipped text file per day (288 epochs). Stations come from
DataHoldings.txt; the files that exist come from each station's directory listing,
because DataHoldings spans hide internal gaps.

Resumable: a file already on disk that opens as a valid zip is kept. Each download
goes to a .part name and is renamed once it checks out. A provenance record is
written at the end; the run exits nonzero if no file is on disk afterwards.

    uv run python -m gnss_forecasting.fetch_kenv --out data/gnss --log logs/fetch_kenv.log
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://geodesy.unr.edu"
HOLDINGS_URL = f"{BASE}/NGLStationPages/DataHoldings.txt"
KENV_URL = f"{BASE}/gps_timeseries/IGS20/kenv"
USER_AGENT = "gnss-forecasting-fetch/0.1"
# Same box as the Türkiye set in the sibling gnssdl repo (lat 35.5-42.5 N, lon 25.5-45 E).
DEFAULT_BOX = (35.5, 42.5, 25.5, 45.0)

LOG = None


def log(msg: str) -> None:
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    if LOG is not None:
        LOG.write(line + "\n")
        LOG.flush()


def get(url: str, retries: int = 5, timeout: float = 60.0) -> bytes | None:
    """GET with retries; returns None on 404."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = f"HTTP {e.code}"
        except Exception as e:  # network errors, timeouts
            err = f"{type(e).__name__}: {e}"
        wait = min(60, 2**attempt)
        log(f"retry {attempt}/{retries} {url} ({err}); waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"failed after {retries} attempts: {url}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_ok(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None and len(z.namelist()) > 0
    except Exception:
        return False


def stations_in_box(holdings: Path, box: tuple[float, float, float, float]) -> list[dict]:
    lat0, lat1, lon0, lon1 = box
    out = []
    with open(holdings, encoding="latin-1") as f:
        next(f)  # header
        for line in f:
            p = line.split()
            if len(p) < 11:
                continue
            lat, lon = float(p[1]), float(p[2])
            lon = (lon + 180.0) % 360.0 - 180.0
            if lat0 <= lat <= lat1 and lon0 <= lon <= lon1:
                out.append({"sta": p[0], "lat": lat, "lon": lon, "start": p[7], "end": p[8]})
    return out


def list_station(sta: str) -> list[str]:
    body = get(f"{KENV_URL}/{sta}/")
    if body is None:
        return []
    names = re.findall(rf'href="({re.escape(sta)}\.\d{{4}}\.kenv\.zip)"', body.decode("latin-1"))
    return sorted(set(names))


def fetch_one(sta: str, name: str, root: Path) -> dict:
    dest = root / "kenv" / sta / name
    year = int(name.split(".")[1])
    row = {"sta": sta, "year": year, "file": str(dest.relative_to(root))}
    if dest.exists() and zip_ok(dest):
        return {**row, "status": "kept", "bytes": dest.stat().st_size, "sha256": sha256(dest)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = get(f"{KENV_URL}/{sta}/{name}")
    if data is None:
        return {**row, "status": "missing", "bytes": 0, "sha256": ""}
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    if not zip_ok(part):
        part.unlink()
        return {**row, "status": "bad_zip", "bytes": len(data), "sha256": ""}
    part.rename(dest)
    return {**row, "status": "fetched", "bytes": len(data), "sha256": sha256(dest)}


def git_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True)
        d = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True)
        return c.stdout.strip() + ("+dirty" if d.stdout.strip() else "")
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/gnss"))
    ap.add_argument("--log", type=Path, default=Path("logs/fetch_kenv.log"))
    ap.add_argument("--box", type=float, nargs=4, default=DEFAULT_BOX, metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stations", nargs="*", help="limit to these station codes")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    LOG = open(args.log, "a", buffering=1)
    root = args.out
    (root / "meta").mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    log(f"start argv={sys.argv} out={root} box={args.box} workers={args.workers}")

    holdings = root / "meta" / "DataHoldings.txt"
    body = get(HOLDINGS_URL)
    if body is None:
        log("DataHoldings.txt not found")
        return 2
    holdings.write_bytes(body)
    stations = stations_in_box(holdings, tuple(args.box))
    if args.stations:
        keep = set(args.stations)
        stations = [s for s in stations if s["sta"] in keep]
    log(f"{len(stations)} stations in box")
    with open(root / "meta" / "kenv_stations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sta", "lat", "lon", "start", "end"])
        w.writeheader()
        w.writerows(stations)

    jobs: list[tuple[str, str]] = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(list_station, s["sta"]): s["sta"] for s in stations}
        for fut in as_completed(futs):
            jobs += [(futs[fut], n) for n in fut.result()]
    jobs.sort()
    log(f"{len(jobs)} station-year files listed on NGL")

    rows: list[dict] = []
    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_one, sta, name, root) for sta, name in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            done_bytes += r["bytes"]
            el = time.time() - t0
            eta = el / i * (len(jobs) - i)
            log(f"[{i}/{len(jobs)}] {r['status']:8s} {r['file']} {r['bytes'] / 1e6:.1f} MB "
                f"total {done_bytes / 1e9:.2f} GB {done_bytes / 1e6 / max(el, 1e-9):.2f} MB/s ETA {eta / 60:.0f} min")

    rows.sort(key=lambda r: (r["sta"], r["year"]))
    man = root / "kenv_manifest.csv"
    tmp = man.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sta", "year", "file", "status", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    tmp.rename(man)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    on_disk = counts.get("fetched", 0) + counts.get("kept", 0)
    prov = {
        "tool": "gnss_forecasting.fetch_kenv",
        "argv": sys.argv,
        "parameters": {"out": str(root), "box": list(args.box), "workers": args.workers, "stations": args.stations},
        "source": {"holdings_url": HOLDINGS_URL, "kenv_url": KENV_URL},
        "commit": git_commit(),
        "versions": {"python": platform.python_version(), "platform": platform.platform()},
        "inputs": {"DataHoldings.txt": {"sha256": sha256(holdings), "bytes": holdings.stat().st_size}},
        "started_utc": started,
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stations_in_box": len(stations),
        "files_listed": len(jobs),
        "status_counts": counts,
        "bytes_on_disk": sum(r["bytes"] for r in rows if r["status"] in ("fetched", "kept")),
        "manifest": {"path": str(man.relative_to(root)), "sha256": sha256(man)},
        "complete": on_disk == len(jobs) and on_disk > 0,
    }
    ptmp = root / "kenv_provenance.json.tmp"
    ptmp.write_text(json.dumps(prov, indent=2))
    ptmp.rename(root / "kenv_provenance.json")
    log(f"done: {counts}; {on_disk}/{len(jobs)} on disk; complete={prov['complete']}")
    return 0 if on_disk > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
