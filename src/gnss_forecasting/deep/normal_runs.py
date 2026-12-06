"""Train the normal-data encoders: one shared model per train-year fold, then a fine-tune per eligible area.

    uv run --extra deep python -u -m gnss_forecasting.deep.normal_runs --areas runs/stack/v3/areas.json \
        --out runs/normal/v1 --dry-run
    uv run --extra deep python -u -m gnss_forecasting.deep.normal_runs --areas runs/stack/v3/areas.json \
        --out runs/normal/v1

Fold Y (each train year) leaves out every window that shares a day with year Y or its WINDOW - 1 days before
(pretrain.py --exclude-year), so the model that scores year Y has seen none of the days it scores, and none of
the 120 days before an event of that year. Shared model: all stations except the held-out share,
SHARED_STEPS steps. Area fine-tune: starts from the fold's shared best.pt, trains on the area's stations for
AREA_STEPS steps at AREA_LR, and keeps whichever of the two is better on the area's held-out stations
(best.pt). Only the areas listed as eligible in --areas get a fine-tune (the user's rule: no model for areas with
few covered events).

Runs one after another; a run whose provenance.json exists and is not empty is skipped, so the driver can be
restarted. Each run logs per step to its own OUT/<fold>/<name>/train.log; this driver logs to OUT/driver.log and
writes OUT/plan.json (the runs, their arguments, the areas). Exits nonzero when a run fails.

Quiet-data LSTM folds (2026-12-01): --no-areas --arch lstm --layers 2 --quiet trains one shared LSTM per fold on
quiet windows only (deep/quiet.py), with no area fine-tunes; recon.py --normal then scores every day with them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from .. import protocol as P

HOLDOUT_SHARE = 0.2
SHARED_STEPS = 6000
SHARED_EVAL = 250
AREA_STEPS = 1500
AREA_LR = 2e-4
AREA_WARMUP = 100
AREA_EVAL = 100
FOLDS = list(range(P.DEV_START.year, P.VAL_START.year))


def plan(areas: list[str], out: Path, cube: Path, scatter: Path, workers: int, extra=()) -> list[dict]:
    common = ["--cube", str(cube), "--scatter", str(scatter), "--holdout-share", str(HOLDOUT_SHARE),
              "--workers", str(workers), *extra]
    runs = []
    for y in FOLDS:
        shared = out / str(y) / "shared"
        runs.append({"fold": y, "name": "shared", "out": str(shared),
                     "args": common + ["--out", str(shared), "--exclude-year", str(y), "--steps", str(SHARED_STEPS),
                                       "--eval-every", str(SHARED_EVAL)]})
        for a in areas:
            o = out / str(y) / a
            runs.append({"fold": y, "name": a, "out": str(o),
                         "args": common + ["--out", str(o), "--exclude-year", str(y), "--area", a,
                                           "--init", str(shared / "best.pt"), "--steps", str(AREA_STEPS),
                                           "--lr", str(AREA_LR), "--warmup", str(AREA_WARMUP),
                                           "--eval-every", str(AREA_EVAL), "--log-every", "25"]})
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--areas", type=Path, help="areas.json of a stack run (its 'eligible' list)")
    ap.add_argument("--no-areas", action="store_true", help="shared models only, no area fine-tunes")
    ap.add_argument("--arch", choices=("transformer", "lstm"), default="transformer")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--quiet", action="store_true", help="train on quiet windows only (deep/quiet.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.no_areas == bool(args.areas):
        ap.error("give exactly one of --areas and --no-areas")
    areas = [] if args.no_areas else json.loads(args.areas.read_text())["eligible"]
    extra = ["--arch", args.arch] + (["--layers", str(args.layers)] if args.layers else []) \
        + (["--quiet"] if args.quiet else [])
    runs = plan(areas, args.out, args.cube, args.scatter, args.workers, extra)
    if args.dry_run:
        for r in runs:
            print(f"{r['fold']} {r['name']:12s} " + " ".join(r["args"]))
        print(f"{len(runs)} runs ({len(FOLDS)} shared, {len(runs) - len(FOLDS)} area fine-tunes)")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps({"areas": areas, "areas_file": str(args.areas), "runs": runs,
                                                    "constants": {k: globals()[k] for k in (
                                                        "HOLDOUT_SHARE", "SHARED_STEPS", "SHARED_EVAL", "AREA_STEPS",
                                                        "AREA_LR", "AREA_WARMUP", "AREA_EVAL", "FOLDS")}}, indent=2))
    logf = open(args.out / "driver.log", "a", buffering=1)

    def log(msg):
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    log(f"start: {len(runs)} runs, areas {areas}")
    for k, r in enumerate(runs, 1):
        prov = Path(r["out"]) / "provenance.json"
        if prov.exists() and prov.stat().st_size > 0:
            log(f"[{k}/{len(runs)}] {r['fold']} {r['name']}: done before, skipped")
            continue
        log(f"[{k}/{len(runs)}] {r['fold']} {r['name']}: start, log {r['out']}/train.log")
        code = subprocess.call([sys.executable, "-u", "-m", "gnss_forecasting.deep.pretrain", *r["args"]],
                               stdout=subprocess.DEVNULL)
        if code != 0:
            log(f"[{k}/{len(runs)}] {r['fold']} {r['name']}: failed with exit code {code}")
            return code
        p = json.loads(prov.read_text())
        log(f"[{k}/{len(runs)}] {r['fold']} {r['name']}: done, best holdout {p['best_holdout_loss']:.4f} at step "
            f"{p['best_step']}, floor {p['zero_floor']:.4f}" + (f", improved on shared: {p['init']['improved']}"
                                                                 if p.get("init") else ""))
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
