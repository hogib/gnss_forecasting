"""Tectonic areas of the box, for analyses kept within one style of faulting.

Polygons of (lon, lat) vertices, drawn by hand on 2026-11-29 around the main fault systems and kept onshore or
on the coast, so that offshore events far from every station (Aegean Sea, Mediterranean, Black Sea) fall in no
area. Where polygons overlap the first one listed wins (the fault zones before the regions around them).

  eaf          East Anatolian Fault zone, Karliova to the Amik basin (left-lateral strike-slip)
  naf_central  North Anatolian Fault from Bolu to Karliova (right-lateral strike-slip)
  marmara      Marmara region and the western North Anatolian Fault branches (strike-slip, transtension)
  west         western Anatolia: Aegean grabens (Gediz, Buyuk Menderes, Simav), Fethiye-Burdur, Isparta angle
               (extension)
  east         eastern Anatolia: Van, Erzurum, Bitlis (convergence, thrust and strike-slip)
  central      central Anatolia and the Adana basin (mixed, low rate)
"""

from __future__ import annotations

import numpy as np

AREAS: dict[str, list[tuple[float, float]]] = {
    "eaf": [(35.6, 36.0), (35.9, 37.0), (36.6, 37.9), (37.6, 38.4), (38.6, 38.9), (39.6, 39.3), (40.8, 39.7),
            (41.6, 39.5), (41.2, 38.8), (40.0, 38.4), (39.0, 37.9), (37.9, 37.5), (37.2, 36.9), (36.8, 36.0),
            (36.4, 35.8)],
    "naf_central": [(31.5, 41.3), (34.0, 41.5), (36.0, 41.3), (37.5, 40.9), (39.5, 40.2), (41.0, 39.8),
                    (41.0, 38.9), (39.5, 39.3), (37.5, 40.1), (36.0, 40.4), (34.0, 40.5), (31.5, 40.3)],
    "marmara": [(26.0, 40.0), (26.0, 41.0), (28.0, 41.4), (31.5, 41.3), (31.5, 40.3), (29.5, 40.0), (27.5, 39.9)],
    "west": [(26.0, 39.6), (27.5, 39.9), (29.5, 40.0), (31.2, 39.9), (31.4, 38.6), (30.8, 37.4), (29.6, 36.5),
             (28.0, 36.6), (27.2, 36.9), (27.0, 37.4), (26.2, 38.2), (26.2, 38.9)],
    "east": [(40.0, 40.9), (43.8, 41.4), (44.8, 39.8), (44.6, 38.2), (44.3, 37.1), (42.5, 37.2), (41.0, 37.6),
             (40.0, 38.4)],
    "central": [(31.2, 39.9), (34.0, 40.5), (36.0, 40.4), (37.5, 40.1), (38.6, 38.9), (37.6, 38.4), (36.6, 37.9),
                (35.9, 37.0), (34.5, 36.7), (33.5, 36.1), (32.5, 36.0), (31.8, 36.5), (31.0, 36.8), (30.8, 37.4),
                (31.4, 38.6)],
}


def inside(lon, lat, poly) -> np.ndarray:
    """Even-odd ray casting; lon, lat scalars or arrays."""
    x, y = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    res = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        res ^= crosses & (x < xc)
    return res


def area_of(lat: float, lon: float) -> str | None:
    for name, poly in AREAS.items():
        if inside(lon, lat, poly):
            return name
    return None
