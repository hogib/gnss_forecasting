"""Inputs of the pretraining: per-station daily channels, neighbours, causal windows and span masking.

Station channels (float32, day axis last), each scaled by the station's own trailing spread so that stations
are comparable, NaN -> 0 with a validity flag:
  0-2  residual increments east, north, up (features.increments + features.remove_common_mode), divided by
       their standard deviation over the baseline days [t - BASE_GAP - BASE_DAYS + 1, t - BASE_GAP] of the
       window's last day t (the same baseline as the logistic features)
  3-4  sub-daily scatter, horizontal and up, network part removed (as in features.scatter_z), minus its
       baseline mean and divided by its baseline spread, same baseline
  5    1 where the increments are defined
  6    1 where the scatter is defined
A window of WINDOW days ends on day t and holds only days t - WINDOW + 1 .. t, scaled with the spreads known on
day t: nothing after t enters. The model input stacks the target station's channels, a mask-indicator channel,
and for each of K neighbours (nearest stations within NEIGHBOUR_KM) its 7 channels plus log distance and the
sine and cosine of its azimuth.

Pretraining task: random spans of the target's days are hidden (its channels set to 0, mask channel 1); the
model predicts, on every hidden day, the target's residual displacement since the start of its span (cumulative
sum of the scaled increments), east, north and up. The loss counts hidden days whose increment is defined.
"""

from __future__ import annotations

import numpy as np

from .. import features as F
from ..labels import haversine_km

WINDOW = 128
K_NEIGHBOURS = 4
NEIGHBOUR_KM = 150.0
MASK_SHARE = 0.15
SPAN_MIN, SPAN_MAX = 5, 20
MIN_VALID_SHARE = 0.5                  # of the target's increments in a window
N_STATION_CH = 7
N_GEOM_CH = 3


def _baseline_stats(x):
    lo, hi = F.BASE_GAP + F.BASE_DAYS - 1, F.BASE_GAP
    m1 = F.trailing_mean(x, lo, hi, F.BASE_MIN)
    m2 = F.trailing_mean(x ** 2, lo, hi, F.BASE_MIN)
    with np.errstate(invalid="ignore"):
        sd = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
    return m1, np.where(sd > 0, sd, np.nan)


def station_arrays(pos, step, lat, lon, lsc):
    """Raw (unscaled) series and the day-t scale of every station.

    Returns r (S, 3, D) residual increments, sc (S, 2, D) scatter with the network part removed,
    r_sd (S, 3, D) and sc_mean, sc_sd (S, 2, D): baseline statistics as known on each day.
    """
    p = np.transpose(pos, (0, 2, 1))
    r = F.remove_common_mode(F.increments(p, step), lat, lon)
    _, r_sd = _baseline_stats(r)
    lsc_t = np.transpose(lsc, (0, 2, 1)).astype(np.float64)
    import warnings
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.stack([np.nanmean(lsc_t[:, :2], axis=1), lsc_t[:, 2]], axis=1)
    valid = np.isfinite(v)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    far = (d > F.FAR_KM).astype(float)
    num = np.einsum("sf,fcd->scd", far, np.where(valid, v, 0.0))
    cnt = np.einsum("sf,fcd->scd", far, valid.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = v - np.where(cnt >= F.FAR_MIN, num / cnt, np.nan)
    sc_mean, sc_sd = _baseline_stats(sc)
    return r, sc, r_sd, sc_mean, sc_sd


def neighbours(lat, lon, k=K_NEIGHBOURS, max_km=NEIGHBOUR_KM):
    """(S, k) indices (-1 where none) and (S, k, 3) geometry: log10 km, sin and cos of the azimuth."""
    s = len(lat)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(d, np.inf)
    idx = np.full((s, k), -1, dtype=np.int64)
    geom = np.zeros((s, k, N_GEOM_CH), dtype=np.float32)
    for i in range(s):
        order = [j for j in np.argsort(d[i]) if d[i, j] <= max_km][:k]
        for n, j in enumerate(order):
            idx[i, n] = j
            dy = lat[j] - lat[i]
            dx = (lon[j] - lon[i]) * np.cos(np.radians(lat[i]))
            az = np.arctan2(dx, dy)
            geom[i, n] = (np.log10(d[i, j]), np.sin(az), np.cos(az))
    return idx, geom


def window_channels(arr, i: int, t: int) -> np.ndarray:
    """Station i's 7 channels over days t - WINDOW + 1 .. t, scaled with the statistics of day t."""
    r, sc, r_sd, sc_mean, sc_sd = arr
    a = t - WINDOW + 1
    out = np.zeros((N_STATION_CH, WINDOW), dtype=np.float32)
    lo = max(a, 0)
    sl = slice(lo, t + 1)
    off = lo - a
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = r[i, :, sl] / r_sd[i, :, t][:, None]
        ss = (sc[i, :, sl] - sc_mean[i, :, t][:, None]) / sc_sd[i, :, t][:, None]
    okr = np.isfinite(rr).all(axis=0)
    oks = np.isfinite(ss).all(axis=0)
    out[0:3, off:] = np.where(okr, rr, 0.0)
    out[3:5, off:] = np.where(oks, ss, 0.0)
    out[5, off:] = okr
    out[6, off:] = oks
    return out


def window_ok(arr, i: int, t: int) -> bool:
    """The target's day-t scale is known and at least MIN_VALID_SHARE of its window increments are defined."""
    r, _, r_sd, _, _ = arr
    if t - WINDOW + 1 < 0 or not np.isfinite(r_sd[i, :, t]).all():
        return False
    ok = np.isfinite(r[i, :, t - WINDOW + 1:t + 1]).all(axis=0)
    return ok.mean() >= MIN_VALID_SHARE


def spans_mask(rng: np.random.Generator, length=WINDOW, share=MASK_SHARE) -> np.ndarray:
    """Boolean mask of random spans covering about `share` of the days."""
    m = np.zeros(length, dtype=bool)
    target = int(round(share * length))
    while m.sum() < target:
        n = int(rng.integers(SPAN_MIN, SPAN_MAX + 1))
        a = int(rng.integers(0, length - n + 1))
        m[a:a + n] = True
    return m


def span_targets(target_ch: np.ndarray, mask: np.ndarray):
    """Cumulative scaled increments since the start of each hidden span (3, L) and the loss weight (L,)."""
    inc = target_ch[0:3] * target_ch[5]
    out = np.zeros((3, len(mask)), dtype=np.float32)
    acc = np.zeros(3, dtype=np.float32)
    for d in range(len(mask)):
        if mask[d]:
            if d == 0 or not mask[d - 1]:
                acc[:] = 0.0
            acc += inc[:, d]
            out[:, d] = acc
    weight = (mask & (target_ch[5] > 0)).astype(np.float32)
    return out, weight


def model_input(arr, nb_idx, nb_geom, i: int, t: int, mask: np.ndarray | None):
    """(C, L) input: target channels (hidden where mask), mask channel, then K neighbours' channels + geometry."""
    tgt = window_channels(arr, i, t)
    m = np.zeros(WINDOW, dtype=bool) if mask is None else mask
    shown = tgt.copy()
    shown[:, m] = 0.0
    blocks = [shown, m[None].astype(np.float32)]
    for n in range(nb_idx.shape[1]):
        j = nb_idx[i, n]
        if j < 0:
            blocks.append(np.zeros((N_STATION_CH + N_GEOM_CH, WINDOW), dtype=np.float32))
            continue
        blocks.append(window_channels(arr, j, t))
        blocks.append(np.repeat(nb_geom[i, n][:, None], WINDOW, axis=1))
    return np.concatenate(blocks, axis=0), tgt


def n_input_channels(k=K_NEIGHBOURS) -> int:
    return N_STATION_CH + 1 + k * (N_STATION_CH + N_GEOM_CH)
