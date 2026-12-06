import datetime as dt

import numpy as np

from gnss_forecasting import completeness as C


def _gr(n, b=1.0, m0=2.95, seed=0):
    """Gutenberg-Richter magnitudes above m0, rounded to 0.1 as a catalog reports them."""
    rng = np.random.default_rng(seed)
    return np.round(m0 + rng.exponential(1 / (b * np.log(10)), n), 1)


def test_maxc_and_b_on_a_complete_catalog():
    m = _gr(20000, b=1.0)
    assert C.maxc(m) == 3.0
    b, se, n = C.b_value(m, 3.5)
    assert abs(b - 1.0) < 3 * se and n == (m >= 3.5 - 1e-9).sum()
    r = C.describe(m, np.random.default_rng(1))
    assert abs(r["completeness_35"] - 1) < 0.08


def test_missing_small_events_raise_mc_and_lower_completeness():
    m = _gr(20000, b=1.0, seed=2)
    rng = np.random.default_rng(3)
    keep = (m >= 3.3) | (rng.random(len(m)) < 0.3)                     # 70% of 3.0-3.2 lost
    r = C.describe(m[keep], np.random.default_rng(4))
    assert r["mc_maxc"] == 3.3
    assert r["completeness_35"] < 0.8


def test_maxc_tie_takes_the_lowest_bin():
    assert C.maxc(np.array([3.0, 3.0, 3.1, 3.1, 3.4])) == 3.0


def test_small_groups_get_counts_only():
    r = C.describe(np.array([3.0, 3.6, 4.1]), np.random.default_rng(0))
    assert r == {"n": 3, "n_ge35": 2, "n_ge4": 1}


def test_read_stops_before_the_validation_years(tmp_path):
    p = tmp_path / "cat.csv"
    rows = ["time,latitude,longitude,depth_km,magnitude,mag_type,author,event_id,place",
            "2008-12-31 10:00:00,38.0,28.0,5,3.1,MD,EMSC,a,x",
            "2009-01-02 10:00:00,38.5,27.5,5,3.4,ml,EMSC,b,x",
            "2013-12-31 23:00:00,38.0,28.0,5,4.0,ML,EMSC,c,x",
            "2014-01-01 00:00:01,38.0,28.0,5,4.5,ML,EMSC,d,x"]
    p.write_text("\n".join(rows) + "\n")
    ev = C.read(p, dt.date(2009, 1, 1))
    assert [e["mag"] for e in ev] == [3.4, 4.0]
    assert [e["type"] for e in ev] == ["ML", "ML"]
    assert ev[0]["area"] == "west"
