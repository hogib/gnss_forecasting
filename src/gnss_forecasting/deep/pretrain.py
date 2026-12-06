"""Self-supervised pretraining of the GNSS window encoder (masked span reconstruction, see data.py).

    uv run --extra deep python -u -m gnss_forecasting.deep.pretrain --cube data/cube/cube.npz \
        --scatter data/cube/scatter.npz --out runs/pretrain/v1 --steps 20000 --batch 256

Only windows whose last day falls in the train years are used (they hold no day after 2013-12-31); asking for
a later end is refused. HOLDOUT_SHARE of the stations are never trained on: their windows give the holdout
loss, next to the loss of predicting zero displacement on the same windows (the floor to beat).

Normal-data folds (deep/normal_runs.py): --exclude-year Y drops every window that shares a day with
[Y-01-01 - (WINDOW - 1) days, Y-12-31], so no day of a window scored in year Y is trained on. --area NAME trains
only on the stations of that area (areas.py) and measures the holdout loss on the held-out stations of the area.
--init CKPT starts from a checkpoint and evaluates it before the first step; best.pt is then the better of the
starting model and the fine-tuned one on the area's holdout, and provenance.json says which.

--arch lstm trains the bidirectional LSTM of model.py on the same task. --quiet keeps only quiet windows
(deep/quiet.py: no M >= 4 within 100 km in the window or the 30 days after, no M >= 5 within 100 km from a year
before), for training and for the holdout loss, so the model learns from days with no earthquake near.

Logs, line-buffered to OUT/train.log and stdout, every --log-every steps: step, training loss, learning rate,
steps/s, ETA; every --eval-every steps the holdout loss. Writes OUT/last.pt and OUT/best.pt (lowest holdout
loss; model state, config, step) and OUT/provenance.json (argv, parameters, commit, versions, input hashes,
final losses). Exits nonzero when no window qualifies.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .. import protocol as P
from ..fetch_kenv import git_commit, sha256
from ..areas import area_of
from . import data as D
from .model import make, masked_mse
from .quiet import BIG_BEFORE, BIG_MAG, QUIET_AFTER, QUIET_KM, QUIET_MAG, quiet_windows

HOLDOUT_SHARE = 0.1
EVAL_WINDOWS = 4096


class Windows(Dataset):
    def __init__(self, arr, nb_idx, nb_geom, pairs, seed=0, fixed=False):
        self.arr, self.nb_idx, self.nb_geom, self.pairs = arr, nb_idx, nb_geom, pairs
        self.seed, self.fixed = seed, fixed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        i, t = self.pairs[k]
        rng = np.random.default_rng((self.seed, k) if self.fixed else None)
        mask = D.spans_mask(rng)
        x, tgt = D.model_input(self.arr, self.nb_idx, self.nb_geom, i, t, mask)
        y, w = D.span_targets(tgt, mask)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)


def build_pairs(arr, stations_ok, first: int, last: int, excluded=None):
    """excluded: (a, b) day indices; a window ending on t is dropped when [t - WINDOW + 1, t] meets [a, b]."""
    def keep(t):
        return excluded is None or t < excluded[0] or t - D.WINDOW + 1 > excluded[1]
    return [(i, t) for i in stations_ok for t in range(first, last + 1) if keep(t) and D.window_ok(arr, i, t)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first-end", default=P.DEV_START.isoformat(), help="first window end day")
    ap.add_argument("--last-end", default=(P.VAL_START - dt.timedelta(days=1)).isoformat(), help="last window end day")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--holdout-share", type=float, default=HOLDOUT_SHARE)
    ap.add_argument("--exclude-year", type=int, help="train-year fold to leave out (with its WINDOW-1 days before)")
    ap.add_argument("--area", help="train and evaluate on this area's stations only (areas.py)")
    ap.add_argument("--init", type=Path, help="checkpoint to start from")
    ap.add_argument("--arch", choices=("transformer", "lstm"), default="transformer")
    ap.add_argument("--quiet", action="store_true", help="train and evaluate on quiet windows only (quiet.py)")
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog/emsc_m3.csv"), help="for --quiet")
    args = ap.parse_args(argv)

    last_end = dt.date.fromisoformat(args.last_end)
    if last_end >= P.VAL_START:
        print("refusing: pretraining windows must end before the validation years", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    logf = open(args.out / "train.log", "a", buffering=1)

    def log(msg):
        line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cube = np.load(args.cube)
    sc = np.load(args.scatter)
    assert list(sc["stations"]) == list(cube["stations"]) and list(sc["days"]) == list(cube["days"])
    days = [dt.date.fromisoformat(d) for d in cube["days"]]
    log(f"start argv={sys.argv} device={args.device}")
    arr = D.station_arrays(cube["pos"], cube["step"], cube["lat"], cube["lon"], sc["lsc"])
    nb_idx, nb_geom = D.neighbours(cube["lat"], cube["lon"])
    s = len(cube["stations"])
    hold = set(rng.choice(s, size=max(1, round(args.holdout_share * s)), replace=False).tolist())
    first = days.index(dt.date.fromisoformat(args.first_end))
    last = days.index(last_end)
    excluded = None
    if args.exclude_year is not None:
        a = days.index(dt.date(args.exclude_year, 1, 1)) - (D.WINDOW - 1)
        b = days.index(dt.date(args.exclude_year, 12, 31))
        excluded = (a, b)
        log(f"fold {args.exclude_year}: windows meeting days {days[max(a, 0)]} .. {days[b]} are left out")
    pool = list(range(s))
    if args.area:
        pool = [i for i in pool if area_of(float(cube["lat"][i]), float(cube["lon"][i])) == args.area]
        log(f"area {args.area}: {len(pool)} stations, {len([i for i in pool if i in hold])} of them held out")
    train_pairs = build_pairs(arr, [i for i in pool if i not in hold], first, last, excluded)
    hold_pairs = build_pairs(arr, sorted(i for i in pool if i in hold), first, last, excluded)
    n_all = (len(train_pairs), len(hold_pairs))
    if args.quiet:
        from ..stack import read_catalog
        n_known = sum(d < P.VAL_START for d in days)
        q = quiet_windows(read_catalog(args.catalog), cube["lat"], cube["lon"], days, D.WINDOW, n_known)
        train_pairs = [(i, t) for i, t in train_pairs if q[i, t]]
        hold_pairs = [(i, t) for i, t in hold_pairs if q[i, t]]
        log(f"quiet windows only: {len(train_pairs)} of {n_all[0]} train windows and {len(hold_pairs)} of "
            f"{n_all[1]} holdout windows kept")
    log(f"{s} stations ({len(hold)} held out), {len(train_pairs)} train windows, {len(hold_pairs)} holdout windows")
    if not train_pairs or not hold_pairs:
        log("no window qualifies")
        return 1
    eval_pairs = [hold_pairs[k] for k in rng.choice(len(hold_pairs), min(EVAL_WINDOWS, len(hold_pairs)), replace=False)]

    train_ds = Windows(arr, nb_idx, nb_geom, train_pairs, seed=args.seed)
    eval_ds = Windows(arr, nb_idx, nb_geom, eval_pairs, seed=args.seed + 1, fixed=True)
    sampler = RandomSampler(train_ds, replacement=True, num_samples=args.steps * args.batch,
                            generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=args.device.startswith("cuda"))
    eval_loader = DataLoader(eval_ds, batch_size=args.batch, num_workers=args.workers)

    in_ch = D.n_input_channels()
    config = {"arch": args.arch, "in_ch": in_ch, "d_model": args.d_model, "layers": args.layers,
              "heads": args.heads, "dropout": args.dropout, "window": D.WINDOW, "k_neighbours": D.K_NEIGHBOURS,
              "neighbour_km": D.NEIGHBOUR_KM, "mask_share": D.MASK_SHARE, "spans": [D.SPAN_MIN, D.SPAN_MAX]}
    model = make(config)
    init_step = None
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        init_step = ck["step"]
    model.to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * frac))

    def evaluate():
        model.eval()
        tot = zero = n = 0.0
        with torch.no_grad():
            for x, y, w in eval_loader:
                x, y, w = x.to(args.device), y.to(args.device), w.to(args.device)
                ws = 3 * w.sum().item()
                tot += masked_mse(model(x), y, w).item() * ws
                zero += masked_mse(torch.zeros_like(y), y, w).item() * ws
                n += ws
        model.train()
        return tot / max(n, 1), zero / max(n, 1)

    log(f"model {n_params} parameters, config {json.dumps(config)}")
    best, t0, run_loss, run_n, ev = float("inf"), time.time(), 0.0, 0, (float("nan"), float("nan"))
    best_step, init_loss = None, None
    if args.init:
        ev = evaluate()
        init_loss = best = ev[0]
        best_step = 0
        log(f"step 0 (from {args.init}) holdout loss {ev[0]:.4f} (zero-displacement floor {ev[1]:.4f})")
        state = {"model": model.state_dict(), "config": config, "step": 0, "holdout_loss": ev[0],
                 "from": str(args.init)}
        torch.save(state, args.out / "best.pt.tmp")
        os.replace(args.out / "best.pt.tmp", args.out / "best.pt")
    for step, (x, y, w) in enumerate(loader):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y, w = x.to(args.device, non_blocking=True), y.to(args.device), w.to(args.device)
        loss = masked_mse(model(x), y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.item()
        run_n += 1
        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            el = time.time() - t0
            log(f"step {done}/{args.steps} loss {run_loss / run_n:.4f} lr {lr_at(step):.2e} "
                f"{done / el:.2f} steps/s ETA {(args.steps - done) / (done / el) / 60:.1f} min")
            run_loss, run_n = 0.0, 0
        if done % args.eval_every == 0 or done == args.steps:
            ev = evaluate()
            log(f"step {done} holdout loss {ev[0]:.4f} (zero-displacement floor {ev[1]:.4f})")
            state = {"model": model.state_dict(), "config": config, "step": done, "holdout_loss": ev[0]}
            torch.save(state, args.out / "last.pt.tmp")
            os.replace(args.out / "last.pt.tmp", args.out / "last.pt")
            if ev[0] < best:
                best, best_step = ev[0], done
                torch.save(state, args.out / "best.pt.tmp")
                os.replace(args.out / "best.pt.tmp", args.out / "best.pt")
    prov = {"tool": "gnss_forecasting.deep.pretrain", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
            "parameters": vars(args) | {"device": args.device}, "config": config, "parameters_count": n_params,
            "inputs": {"cube": sha256(args.cube), "scatter": sha256(args.scatter)},
            "held_out_stations": sorted(cube["stations"][sorted(hold)].tolist()),
            "windows": {"train": len(train_pairs), "holdout": len(hold_pairs), "eval": len(eval_pairs),
                        "train_before_quiet": n_all[0], "holdout_before_quiet": n_all[1]},
            "quiet": {"km": QUIET_KM, "mag": QUIET_MAG, "after_days": QUIET_AFTER, "big_mag": BIG_MAG,
                      "big_before_days": BIG_BEFORE, "catalog": str(args.catalog),
                      "catalog_sha256": sha256(args.catalog)} if args.quiet else None,
            "final_holdout_loss": ev[0], "zero_floor": ev[1], "best_holdout_loss": best, "best_step": best_step,
            "init": {"checkpoint": str(args.init), "step": init_step, "holdout_loss": init_loss,
                     "improved": best_step not in (None, 0)} if args.init else None,
            "fold_excluded_year": args.exclude_year, "area": args.area,
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    (args.out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    log(f"done: best holdout loss {best:.4f}, zero floor {ev[1]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
