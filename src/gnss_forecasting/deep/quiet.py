"""Quiet windows: training data with no earthquake near the station (decided with the user on 2026-12-01).

A window of WINDOW days ending on day t at a station is quiet when
  - no catalog event of magnitude >= QUIET_MAG has its epicentre within QUIET_KM of the station on any day from
    the window's first day to QUIET_AFTER days after t (so the window holds no approach to, and no motion of,
    such an event), and
  - no event of magnitude >= BIG_MAG lies within QUIET_KM from BIG_BEFORE days before the window's first day to
    QUIET_AFTER days after t (so no postseismic motion of a large event either).
A window whose t + QUIET_AFTER passes the last day given is not quiet: what follows it is not known.

A model trained only on quiet windows (pretrain.py --quiet) has seen neither the days before an earthquake nor
the days after one; scored on every day (recon.py), its error before events is then the test.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from ..labels import haversine_km

QUIET_KM = 100.0
QUIET_MAG = 4.0
QUIET_AFTER = 30
BIG_MAG = 5.0
BIG_BEFORE = 365


def _any_in(hit: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """For each day index t: does hit (S, D) hold a True in days lo[t] .. hi[t] (clipped to the array)?"""
    c = np.concatenate([np.zeros((hit.shape[0], 1), dtype=np.int64), np.cumsum(hit, axis=1)], axis=1)
    d = hit.shape[1]
    return c[:, np.clip(hi + 1, 0, d)] - c[:, np.clip(lo, 0, d)] > 0


def quiet_windows(cat: list[dict], lat, lon, days: list[dt.date], window: int, n_known: int) -> np.ndarray:
    """(S, D) bool: True where the window ending on that day at that station is quiet.

    Args:
        cat: Events with day, mag, lat, lon (stack.read_catalog; it stops at the end of the train years).
        lat, lon: Station coordinates.
        days: The cube's days.
        window: Window length in days.
        n_known: Days of the cube for which the catalog is complete (the train years end here).
    """
    s, d = len(lat), len(days)
    index = {day: k for k, day in enumerate(days)}
    hit = np.zeros((s, d), dtype=bool)
    big = np.zeros((s, d), dtype=bool)
    for e in cat:
        k = index.get(e["day"])
        if k is None or e["mag"] < QUIET_MAG:
            continue
        near = haversine_km(lat, lon, e["lat"], e["lon"]) < QUIET_KM
        hit[near, k] = True
        if e["mag"] >= BIG_MAG:
            big[near, k] = True
    t = np.arange(d)
    first = t - window + 1
    quiet = ~_any_in(hit, first, t + QUIET_AFTER) & ~_any_in(big, first - BIG_BEFORE, t + QUIET_AFTER)
    quiet[:, t + QUIET_AFTER >= n_known] = False
    return quiet
