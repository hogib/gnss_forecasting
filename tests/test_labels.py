import datetime as dt

from gnss_forecasting import labels as L
from gnss_forecasting import protocol as P


def test_split_purges_windows_that_cross_a_boundary():
    assert P.split_of(dt.date(2009, 1, 1)) == "train"
    assert P.split_of(dt.date(2013, 12, 17)) == "train"      # window ends 2014-01-01 00:00
    assert P.split_of(dt.date(2013, 12, 18)) == "purged"
    assert P.split_of(dt.date(2014, 1, 1)) == "val"
    assert P.split_of(dt.date(2015, 12, 17)) == "val"
    assert P.split_of(dt.date(2015, 12, 18)) == "purged"
    assert P.split_of(dt.date(2016, 1, 1)) == "test"


def _ev(t, lat=38.2, lon=38.3, mag=5.2, i="e"):
    return {"id": i, "time": dt.datetime.fromisoformat(t), "mag": mag, "lat": lat, "lon": lon}


def test_label_window_is_the_next_14_days():
    days = [dt.date(2010, 1, 1) + dt.timedelta(days=i) for i in range(40)]
    rc = L.cell_of(38.2, 38.3)
    ev = [_ev("2010-01-20T05:00:00")]
    y_all, y_main = L.label_arrays(ev, [True], {rc: 0}, days)
    pos = [days[i] for i in range(len(days)) if y_all[0, i]]
    assert pos[0] == dt.date(2010, 1, 6) and pos[-1] == dt.date(2010, 1, 19) and len(pos) == 14
    assert (y_main == y_all).all()


def test_event_outside_kept_cells_gives_no_label():
    days = [dt.date(2010, 1, 1) + dt.timedelta(days=i) for i in range(40)]
    y_all, _ = L.label_arrays([_ev("2010-01-20T05:00:00", lat=36.0, lon=30.0)], [True],
                              {L.cell_of(38.2, 38.3): 0}, days)
    assert y_all.sum() == 0


def test_gk_window_constants():
    km, days = P.gk_window(5.0)
    assert abs(km - 40.0) < 0.5 and abs(days - 143.7) < 0.5
    km, days = P.gk_window(7.1)
    assert abs(km - 72.8) < 0.5 and abs(days - 925.0) < 2


def test_mainshock_rule():
    ev = [_ev("2011-10-23T10:41:00", 38.7, 43.4, 7.1, "van"),
          _ev("2011-11-09T19:23:00", 38.4, 43.3, 5.6, "after_near"),        # 35 km, 17 days after Van
          _ev("2011-11-20T00:00:00", 37.0, 30.0, 5.0, "far_away"),
          _ev("2012-03-01T00:00:00", 38.5, 43.3, 5.0, "after_130d"),         # inside Van's 925 days / 73 km
          _ev("2014-06-01T00:00:00", 38.5, 43.3, 5.0, "after_950d"),         # outside Van's window
          _ev("2014-06-02T00:00:00", 38.55, 43.3, 6.0, "bigger_next_day"),   # larger than the earlier one
          _ev("2014-07-01T00:00:00", 38.5, 43.3, 5.0, "after_6"),            # inside the M6.0's window
          _ev("2015-08-01T00:00:00", 37.0, 30.1, 5.0, "after_far_away")]     # 619 days after an M5.0: outside
    assert L.mainshock_flags(ev) == [True, False, True, False, True, True, False, True]


def test_ngl_date():
    assert L.ngl_date("15OCT31") == dt.date(2015, 10, 31)
    assert L.ngl_date("95JUN25") == dt.date(1995, 6, 25)
