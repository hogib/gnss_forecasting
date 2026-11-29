"""Checks of the area polygons and the stack's building blocks."""

import datetime as dt

import numpy as np

from gnss_forecasting import stack as S
from gnss_forecasting.areas import area_of


def test_known_places_fall_in_their_area():
    assert area_of(39.09, 28.98) == "west"           # Simav
    assert area_of(38.39, 39.06) == "eaf"            # Elazig-Sivrice
    assert area_of(37.17, 37.03) == "eaf"            # Pazarcik
    assert area_of(38.72, 43.51) == "east"           # Van
    assert area_of(40.76, 29.97) == "marmara"        # Izmit
    assert area_of(39.70, 39.50) == "naf_central"    # Erzincan
    assert area_of(39.90, 32.80) == "central"        # Ankara
    assert area_of(38.50, 25.80) is None             # Aegean Sea
    assert area_of(36.00, 31.20) is None             # off Antalya


def test_station_stat_uses_only_earlier_days():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(3, 400))
    st = S.station_stat(m)
    d = 300
    m2 = m.copy()
    m2[:, d:] += 50.0                                # the event day and after
    assert np.allclose(S.station_stat(m2)[:, d], st[:, d])
    late = m[:, d - 30:d].mean(axis=1)
    early = m[:, d - 120:d - 90].mean(axis=1)
    assert np.allclose(st[:, d], late - early)


def test_year_shift_is_cyclic_within_the_train_years():
    assert S.shift_years(dt.date(2012, 5, 3), 1) == dt.date(2013, 5, 3)
    assert S.shift_years(dt.date(2012, 5, 3), 2) == dt.date(2009, 5, 3)
    assert S.shift_years(dt.date(2012, 2, 29), 1) == dt.date(2013, 2, 28)


def test_admissible_windows_avoid_blocked_days_and_stay_in_train_years():
    cube_days = [dt.date(2007, 1, 1) + dt.timedelta(days=k) for k in range(2557)]   # to 2013-12-31
    days = S.Days(cube_days)
    blocked = np.zeros(len(cube_days), dtype=bool)
    b = days.index(dt.date(2011, 6, 1))
    blocked[b] = True
    cb = np.concatenate([[0], np.cumsum(blocked)])
    ends = np.array([days.index(dt.date(2011, 6, 1)), days.index(dt.date(2011, 6, 2)),
                     days.index(dt.date(2011, 9, 29)), days.index(dt.date(2011, 9, 30)),
                     days.index(dt.date(2008, 12, 31))])
    assert days.admissible(ends, cb).tolist() == [True, False, False, True, False]


def test_placebo_days_wrap_within_the_train_years():
    ev = [{"day": dt.date(2013, 12, 1)}]
    (d,) = S.placebo_days(ev, 60)
    assert dt.date(2009, 1, 1) <= d < dt.date(2014, 1, 1) and d.year == 2009
