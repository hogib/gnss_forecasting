import datetime as dt

import numpy as np

from gnss_forecasting import score as S


def _rows(seed=0, per_day=40):
    rng = np.random.default_rng(seed)
    days = [dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(0, 1826, 7)]
    dd = np.repeat(np.array(days), per_day)
    yrs = np.array([d.year for d in dd])
    x = rng.normal(size=(len(dd), 2))
    p = 1 / (1 + np.exp(-(-4 + 1.5 * x[:, 0])))
    yy = (rng.random(len(dd)) < p).astype(int)
    yy[yrs == 2009] = 0                                                # a year with no positive, as in the data
    return x, yy, yrs, dd


def test_fold_table_shows_the_year_without_positives():
    x, yy, yrs, dd = _rows()
    t = S.fold_table(yy, yrs)
    assert t["2009"]["positives"] == 0 and t["2009"]["cell_days"] == (yrs == 2009).sum()
    assert all(t[str(y)]["positives"] > 0 for y in range(2010, 2014))


def test_loyo_auc_is_the_pooled_auc_of_the_out_of_fold_scores():
    x, yy, yrs, dd = _rows(1)
    s = S.loyo_scores(x, yy, yrs, dd)
    assert np.isfinite(s).all()                                        # 2009 is scored, as negatives only
    a = S.loyo_auc(x, yy, yrs, dd)
    assert a == S.pooled_auc(s, yy, yrs) and a > 0.7
    without = S.pooled_auc(np.where(yrs == 2009, np.nan, s), yy, yrs)
    assert abs(without - a) < 0.02
