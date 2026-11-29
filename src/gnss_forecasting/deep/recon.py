"""Reconstruction-error anomaly measure of the encoder, per station and day, for the stacks (stack.py).

    # one checkpoint for every day (the quick check with the version-1 pretraining)
    uv run --extra deep python -u -m gnss_forecasting.deep.recon --checkpoint runs/pretrain/v1/best.pt \
        --out data/features/recon_v1.npz
    # the normal-data folds of deep/normal_runs.py
    uv run --extra deep python -u -m gnss_forecasting.deep.recon --normal runs/normal/v1 \
        --out data/features/recon_normal_v1.npz

For station s and day t with a qualifying window (data.window_ok), the last RECON_DAYS days of the window are
hidden and the model predicts the station's displacement over them (data.span_targets). The error e(s, t) is
the mean squared error over the hidden days with data; NaN when fewer than RECON_MIN have data. The window holds
days t - WINDOW + 1 .. t only.

Measure recon10: z of log10 e(s, t) against the station's own baseline, the mean and spread of log10 e over days
t - BASE_GAP - BASE_DAYS + 1 .. t - BASE_GAP (the same baseline as the other features, so the measure on day t uses
nothing after t).

With --normal, the day t of year Y is scored by the fold-Y models, which never saw a window touching year Y or
its WINDOW - 1 days before (days before the first train year are scored by the first fold). Each station uses its
area's fine-tune where its area has one, otherwise the fold's shared model.

Writes OUT (npz: stations, days, names, M stations x days x 1, float32) and OUT with .provenance.json. Days from
the validation years on are never scored. Exits nonzero when no station-day is scored.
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
import torch
from torch.utils.data import DataLoader, Dataset

from .. import features as F
from .. import protocol as P
from ..areas import area_of
from ..fetch_kenv import git_commit, sha256
from . import data as D
from .model import Pretrainer

RECON_DAYS = 10
RECON_MIN = 5


class Last(Dataset):
    def __init__(self, arr, nb_idx, nb_geom, pairs):
        self.arr, self.nb_idx, self.nb_geom, self.pairs = arr, nb_idx, nb_geom, pairs
        self.mask = np.zeros(D.WINDOW, dtype=bool)
        self.mask[-RECON_DAYS:] = True

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        i, t = self.pairs[k]
        x, tgt = D.model_input(self.arr, self.nb_idx, self.nb_geom, i, t, self.mask)
        y, w = D.span_targets(tgt, self.mask)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w), k


def load(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    m = Pretrainer(c["in_ch"], c["d_model"], c["layers"], c["heads"], 0.0)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), {"path": str(path), "sha256": sha256(path), "step": ck["step"],
                                 "holdout_loss": ck.get("holdout_loss")}


def errors(model, arr, nb_idx, nb_geom, pairs, device, batch, workers) -> np.ndarray:
    out = np.full(len(pairs), np.nan)
    loader = DataLoader(Last(arr, nb_idx, nb_geom, pairs), batch_size=batch, num_workers=workers)
    with torch.no_grad():
        for x, y, w, k in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            se = ((model(x) - y) ** 2 * w[:, None, :]).sum(dim=(1, 2))
            n = w.sum(dim=1)
            e = (se / (3 * n.clamp_min(1))).cpu().numpy()
            e[n.cpu().numpy() < RECON_MIN] = np.nan
            out[k.numpy()] = e
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="one model for every day")
    src.add_argument("--normal", type=Path, help="output folder of deep/normal_runs.py")
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    cube = np.load(args.cube)
    sc = np.load(args.scatter)
    assert list(sc["stations"]) == list(cube["stations"]) and list(sc["days"]) == list(cube["days"])
    days = [dt.date.fromisoformat(d) for d in cube["days"]]
    nd = sum(d < P.VAL_START for d in days)
    arr = D.station_arrays(cube["pos"], cube["step"], cube["lat"], cube["lon"], sc["lsc"])
    nb_idx, nb_geom = D.neighbours(cube["lat"], cube["lon"])
    s = len(cube["stations"])
    st_area = [area_of(float(cube["lat"][i]), float(cube["lon"][i])) for i in range(s)]

    # (model key) -> list of (station, day); model key = checkpoint path
    groups: dict[str, list] = {}
    if args.checkpoint:
        groups[str(args.checkpoint)] = [(i, t) for i in range(s) for t in range(nd) if D.window_ok(arr, i, t)]
    else:
        plan = json.loads((args.normal / "plan.json").read_text())
        folds = sorted({r["fold"] for r in plan["runs"]})
        for i in range(s):
            for t in range(nd):
                if not D.window_ok(arr, i, t):
                    continue
                y = min(max(days[t].year, folds[0]), folds[-1])
                a = st_area[i] if st_area[i] in plan["areas"] else "shared"
                groups.setdefault(str(args.normal / str(y) / a / "best.pt"), []).append((i, t))
    total = sum(len(v) for v in groups.values())
    print(f"{total} station-days to score with {len(groups)} models", flush=True)
    if total == 0:
        return 1

    err = np.full((s, nd), np.nan)
    used = []
    for k, (path, pairs) in enumerate(sorted(groups.items()), 1):
        model, info = load(Path(path), args.device)
        e = errors(model, arr, nb_idx, nb_geom, pairs, args.device, args.batch, args.workers)
        ii, tt = np.array(pairs).T
        err[ii, tt] = e
        used.append(info | {"station_days": len(pairs), "scored": int(np.isfinite(e).sum())})
        print(f"[{k}/{len(groups)}] {path}: {len(pairs)} station-days, median error {np.nanmedian(e):.3f}",
              flush=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        le = np.log10(err)
    lo, hi = F.BASE_GAP + F.BASE_DAYS - 1, F.BASE_GAP
    m1 = F.trailing_mean(le, lo, hi, F.BASE_MIN)
    m2 = F.trailing_mean(le ** 2, lo, hi, F.BASE_MIN)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
        z = np.where(sd > 0, (le - m1) / sd, np.nan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez_compressed(tmp, stations=cube["stations"], days=cube["days"][:nd], names=np.array(["recon10"]),
                        M=z[..., None].astype(np.float32))
    os.replace(tmp, args.out)
    prov = {"tool": "gnss_forecasting.deep.recon", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
            "inputs": {"cube": sha256(args.cube), "scatter": sha256(args.scatter)},
            "source": str(args.checkpoint or args.normal), "models": used,
            "constants": {"RECON_DAYS": RECON_DAYS, "RECON_MIN": RECON_MIN},
            "station_days_scored": int(np.isfinite(err).sum()), "station_days_with_z": int(np.isfinite(z).sum()),
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k: prov[k] for k in ("station_days_scored", "station_days_with_z")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
