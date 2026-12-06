import datetime as dt

import numpy as np

from gnss_forecasting import features as F


def _synthetic(seed=0, s=30, d=1400):
    rng = np.random.default_rng(seed)
    lat = 37 + 4 * rng.random(s)
    lon = 27 + 14 * rng.random(s)
    vel = rng.normal(0, 0.05, (s, 1, 3))                              # mm/day
    pos = np.cumsum(np.broadcast_to(vel, (s, d, 3)), axis=1) + rng.normal(0, 2, (s, d, 3))
    pos[rng.random((s, d)) < 0.05] = np.nan
    step = np.zeros((s, d), dtype=bool)
    step[3, 700] = True
    pos[3, 700:] += 30.0                                                # an equipment step, logged
    return pos, step, lat, lon


def test_window_sum_matches_a_loop():
    x = np.array([1.0, np.nan, 2.0, 3.0, np.nan, 5.0])
    s, n = F.window_sum(x, 2, 0)                                        # days [t-2, t]
    assert list(s) == [1, 1, 3, 5, 5, 8] and list(n) == [1, 1, 2, 2, 2, 2]
    s, n = F.window_sum(x, 3, 1)                                        # days [t-3, t-1]
    assert list(s) == [0, 1, 1, 3, 5, 5] and list(n) == [0, 1, 1, 2, 2, 2]


def test_gnss_features_use_no_later_day():
    pos, step, lat, lon = _synthetic()
    cells = [(39.0, 33.0), (38.0, 30.0)]
    lsc = np.random.default_rng(3).normal(0.8, 0.1, pos.shape)
    a = F.gnss_cell_days(pos, step, lat, lon, cells, lsc)
    t0 = 1100
    later = pos.copy()
    later[:, t0 + 1:] += np.random.default_rng(1).normal(0, 50, later[:, t0 + 1:].shape)
    lsc2 = lsc.copy()
    lsc2[:, t0 + 1:] += 2.0
    st2 = step.copy()
    st2[:, t0 + 5] = True
    b = F.gnss_cell_days(later, st2, lat, lon, cells, lsc2)
    np.testing.assert_array_equal(a[:, :t0 + 1], b[:, :t0 + 1])
    assert not np.allclose(np.nan_to_num(a[:, t0 + 20:]), np.nan_to_num(b[:, t0 + 20:]))
    assert np.isfinite(a[:, 1000, :4]).all()                            # z defined once the baseline exists
    names = F.GNSS_NAMES
    assert np.isfinite(a[:, 1000, names.index('sH7')]).all() and np.isfinite(a[:, 1000, names.index('sU7')]).all()



def test_logged_step_does_not_show_as_a_transient():
    pos, step, lat, lon = _synthetic()
    p = np.transpose(pos, (0, 2, 1))
    inc = F.increments(p, step)
    assert np.isnan(inc[3, :, 700]).all()
    anom = F.station_anomalies(F.remove_common_mode(inc, lat, lon))
    a90 = anom[90][0][3, 0, 700:800]
    assert np.nanmax(np.abs(a90)) < 15                                  # the 30 mm step is gone


def test_planted_transient_raises_z():
    pos, step, lat, lon = _synthetic(seed=2)
    pos[5, 1200:1260, 0] += np.linspace(0, 20, 60)                      # 20 mm of slow slip over 60 days
    pos[5, 1260:, 0] += 20
    p = np.transpose(pos, (0, 2, 1))
    anom = F.station_anomalies(F.remove_common_mode(F.increments(p, step), lat, lon))
    z = anom[90][1][5, 0]
    assert np.nanmax(z[1250:1300]) > 4 > np.nanmax(np.abs(z[1000:1150]))


def test_rivals_use_no_later_event():
    days = [dt.date(2010, 1, 1) + dt.timedelta(days=i) for i in range(100)]
    m5 = [{"time": dt.datetime(2005, 3, 1), "lat": 38.0, "lon": 30.0}]
    em = [{"time": dt.datetime(2010, 2, 1, 5), "lat": 38.1, "lon": 30.1, "mag": 3.2}]
    a = F.rival_features([(38.0, 30.0)], days, m5, em)
    em2 = em + [{"time": dt.datetime(2010, 3, 1), "lat": 38.0, "lon": 30.0, "mag": 4.0}]
    m52 = m5 + [{"time": dt.datetime(2010, 3, 1), "lat": 38.0, "lon": 30.0}]
    b = F.rival_features([(38.0, 30.0)], days, m52, em2)
    t0 = (dt.date(2010, 2, 28) - days[0]).days
    np.testing.assert_array_equal(a[:, :t0 + 1], b[:, :t0 + 1])
    assert a[0, (dt.date(2010, 2, 1) - days[0]).days, 1] > 0 == a[0, (dt.date(2010, 1, 31) - days[0]).days, 1]


def test_scatter_rise_at_one_station_shows_and_network_rise_does_not():
    pos, step, lat, lon = _synthetic()
    lsc = np.random.default_rng(3).normal(0.8, 0.05, (pos.shape[0], 3, pos.shape[1]))
    base = F.scatter_z(lsc, lat, lon)
    one = lsc.copy()
    one[4, :, 1200:] += 0.5                                            # one station gets noisier
    z1 = F.scatter_z(one, lat, lon)
    assert z1[4, 0, 1210] > 5 and abs(base[4, 0, 1210]) < 4
    net = lsc + np.where(np.arange(pos.shape[1]) >= 1200, 0.5, 0.0)    # the whole network gets noisier
    zn = F.scatter_z(net, lat, lon)
    assert np.nanmax(np.abs(zn[:, :, 1210])) < 4


def test_kept_stations_drops_the_named_codes_and_rejects_unknown_ones():
    import pytest
    assert list(F.kept_stations(["AAAA", "BAND", "CCCC"], ["BAND"])) == [0, 2]
    assert list(F.kept_stations(["AAAA", "BAND"], [])) == [0, 1]
    with pytest.raises(ValueError):
        F.kept_stations(["AAAA"], ["ZZZZ"])
