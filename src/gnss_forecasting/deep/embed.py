"""Cell features from the pretrained encoder, for every issue day of the development years.

    uv run --extra deep python -u -m gnss_forecasting.deep.embed --checkpoint runs/pretrain/v1/best.pt \
        --cube data/cube/cube.npz --scatter data/cube/scatter.npz --labels data/labels \
        --out data/features/deep_embed.npz

1. Every station-day t with a qualifying window (data.window_ok) is encoded without a mask: the window holds
   days t - WINDOW + 1 .. t only.
2. PCA of the station embeddings, fitted on the station-days of the train years only (no label is read),
   keeps N_PC components.
3. Per cell (stations within STATION_RADIUS_KM): mean and maximum of each component over the stations
   embedded on that day -> 2 N_PC features, NaN where no station is.

Writes OUT (npz): cells, days, names (pcK_mean, pcK_max), X (cells x days x 2 N_PC, float32) and OUT with
.provenance.json (argv, checkpoint hash and step, PCA explained variance, commit, versions).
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
import torch

from .. import protocol as P
from ..fetch_kenv import git_commit, sha256
from ..labels import haversine_km
from . import data as D
from .model import Pretrainer

N_PC = 8


def pca_fit(x: np.ndarray, k: int):
    mu = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    var = s ** 2 / (len(x) - 1)
    return mu, vt[:k], var[:k] / var.sum()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cube", type=Path, default=Path("data/cube/cube.npz"))
    ap.add_argument("--scatter", type=Path, default=Path("data/cube/scatter.npz"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--out", type=Path, default=Path("data/features/deep_embed.npz"))
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = Pretrainer(cfg["in_ch"], cfg["d_model"], cfg["layers"], cfg["heads"], 0.0)
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()

    cube = np.load(args.cube)
    sc = np.load(args.scatter)
    days = [dt.date.fromisoformat(d) for d in cube["days"]]
    lab = np.load(args.labels / "labels.npz")
    issue = [dt.date.fromisoformat(d) for d in lab["days"]]
    assert issue[-1] < P.TEST_START
    arr = D.station_arrays(cube["pos"], cube["step"], cube["lat"], cube["lon"], sc["lsc"])
    nb_idx, nb_geom = D.neighbours(cube["lat"], cube["lon"])
    s = len(cube["stations"])
    i0 = days.index(issue[0])
    emb = np.full((s, len(issue), 2 * cfg["d_model"]), np.nan, dtype=np.float32)
    pairs = [(i, i0 + j) for i in range(s) for j in range(len(issue)) if D.window_ok(arr, i, i0 + j)]
    print(f"{len(pairs)} station-days to embed", flush=True)
    for a in range(0, len(pairs), args.batch):
        chunk = pairs[a:a + args.batch]
        x = np.stack([D.model_input(arr, nb_idx, nb_geom, i, t, None)[0] for i, t in chunk])
        e = model.embed(torch.from_numpy(x).to(args.device)).cpu().numpy()
        for (i, t), v in zip(chunk, e):
            emb[i, t - i0] = v
        if (a // args.batch) % 50 == 0:
            print(f"  {a + len(chunk)}/{len(pairs)}", flush=True)

    train_days = np.array([P.DEV_START <= d < P.VAL_START for d in issue])     # the train years
    fit = emb[:, train_days].reshape(-1, emb.shape[-1])
    fit = fit[np.isfinite(fit).all(axis=1)]
    mu, comps, explained = pca_fit(fit.astype(np.float64), N_PC)
    flat = emb.reshape(-1, emb.shape[-1])
    pcs = np.full((flat.shape[0], N_PC), np.nan, dtype=np.float32)
    ok = np.isfinite(flat).all(axis=1)
    pcs[ok] = (flat[ok] - mu) @ comps.T
    pcs = pcs.reshape(s, len(issue), N_PC)

    cells = list(csv.DictReader(open(args.labels / "cells.csv")))
    out = np.full((len(cells), len(issue), 2 * N_PC), np.nan, dtype=np.float32)
    import warnings
    for c, row in enumerate(cells):
        k = np.where(haversine_km(float(row["lat"]), float(row["lon"]), cube["lat"], cube["lon"])
                     <= P.STATION_RADIUS_KM)[0]
        if len(k) == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[c, :, :N_PC] = np.nanmean(pcs[k], axis=0)
            out[c, :, N_PC:] = np.nanmax(pcs[k], axis=0)
    names = [f"pc{j}_mean" for j in range(N_PC)] + [f"pc{j}_max" for j in range(N_PC)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.stem + ".tmp.npz")
    np.savez_compressed(tmp, cells=lab["cells"], days=lab["days"], names=np.array(names), X=out)
    os.replace(tmp, args.out)
    prov = {"tool": "gnss_forecasting.deep.embed", "argv": sys.argv, "commit": git_commit(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
            "checkpoint": {"path": str(args.checkpoint), "sha256": sha256(args.checkpoint), "step": ck["step"],
                           "holdout_loss": ck.get("holdout_loss")},
            "pca": {"n_pc": N_PC, "fitted_on": "station-days of the train years", "explained": explained.tolist()},
            "station_days_embedded": len(pairs), "share_defined": float(np.isfinite(out[..., 0]).mean()),
            "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k: prov[k] for k in ("station_days_embedded", "share_defined")} | {"pca": prov["pca"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
