import datetime as dt

import numpy as np

from gnss_forecasting.etas_contrast import PENALTY, Groups, log_shares, window_counts


def test_gradient_and_shares():
    rng = np.random.default_rng(0)
    gid = np.sort(rng.integers(0, 30, 400))
    g = Groups(gid)
    D, off = rng.normal(size=(400, 3)), rng.normal(size=400)
    O = rng.poisson(0.5, 400).astype(float)
    N = np.add.reduceat(O, g.start)

    def f(b):
        lp = log_shares(off, D, b, g)
        return -np.sum(O * lp) + 0.5 * PENALTY * b @ b, -(D.T @ (O - g.expand(N) * np.exp(lp))) + PENALTY * b

    b = rng.normal(size=3)
    _, gr = f(b)
    fd = [(f(b + e)[0] - f(b - e)[0]) / 2e-6 for e in np.eye(3) * 1e-6]
    assert np.max(np.abs(gr - fd)) < 1e-5
    assert np.allclose(np.add.reduceat(np.exp(log_shares(off, D, b, g)), g.start), 1)
    # A factor common to a window leaves the shares unchanged.
    assert np.allclose(log_shares(off + np.repeat(np.arange(len(g.start)), np.diff(np.r_[g.start, 400])),
                                  D, b, g), log_shares(off, D, b, g))


def test_window_is_the_14_days_after_the_issue_day():
    days = [str(dt.date(2009, 1, 1) + dt.timedelta(days=k)) for k in range(40)]
    obs = np.zeros((1, 40), int)
    obs[0, [0, 1, 14, 15]] = 1                                # 1 Jan, 2 Jan, 15 Jan, 16 Jan
    etas = {"days": np.array(days), "observed": obs, "expected": np.ones((1, 40)),
            "keep": np.ones((1, 40), bool)}
    O, E = window_counts(etas, [dt.date(2009, 1, 1)])
    assert O[0, 0] == 2 and E[0, 0] == 14                      # 2 .. 15 Jan
    etas["keep"][0, 1] = False
    O, E = window_counts(etas, [dt.date(2009, 1, 1)])
    assert O[0, 0] == 1 and E[0, 0] == 13


def test_split_gain_finds_a_planted_rival_signal_and_none_in_noise():
    from gnss_forecasting.etas_contrast import split_gain
    from gnss_forecasting.score import RIVALS, SCATTER, STRAIN, Z
    rng = np.random.default_rng(1)
    names = Z + STRAIN + ["n_gnss"] + SCATTER + RIVALS
    n_days, n_cells = 120, 30
    did = np.repeat(np.arange(n_days), n_cells)
    flat = rng.normal(size=(len(did), len(names)))
    off = rng.normal(size=len(did))
    eta = off + 0.8 * flat[:, names.index("rate")]
    O = np.concatenate([rng.multinomial(40, np.exp(e - e.max()) / np.exp(e - e.max()).sum())
                        for e in eta.reshape(n_days, n_cells)]).astype(float)
    is_val = np.arange(n_days) >= 80
    years = np.where(is_val, 2014, 2010)
    res = split_gain(flat, names, O, off, did, is_val, years)
    assert res["rivals"]["gain_per_event"] > 0.15 and res["rivals"]["events"] == 40 * 40
    assert abs(res["gnss"]["gain_per_event"]) < 0.03
    assert list(res["both"]["by_year"]) == ["2014"]
