"""Checks of the pretraining inputs and model: shapes, masking and that a window uses no later day.
Forward passes only; nothing is trained here."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gnss_forecasting.deep import data as D  # noqa: E402
from gnss_forecasting.deep import pretrain  # noqa: E402
from gnss_forecasting.deep.model import Pretrainer, masked_mse  # noqa: E402


def _arrays(seed=0, s=25, d=1300):
    rng = np.random.default_rng(seed)
    lat = 38 + 2 * rng.random(s)
    lon = 30 + 6 * rng.random(s)
    pos = np.cumsum(rng.normal(0, 1, (s, d, 3)), axis=1) * 0.1 + rng.normal(0, 2, (s, d, 3))
    pos[rng.random((s, d)) < 0.05] = np.nan
    step = np.zeros((s, d), dtype=bool)
    lsc = rng.normal(0.8, 0.05, (s, d, 3))
    return pos, step, lat, lon, lsc


def test_window_uses_no_later_day():
    pos, step, lat, lon, lsc = _arrays()
    arr = D.station_arrays(pos, step, lat, lon, lsc)
    nb_idx, nb_geom = D.neighbours(lat, lon)
    t = 1100
    x1, _ = D.model_input(arr, nb_idx, nb_geom, 3, t, None)
    later_pos, later_lsc = pos.copy(), lsc.copy()
    later_pos[:, t + 1:] += 100.0 * np.random.default_rng(5).normal(size=later_pos[:, t + 1:].shape)
    later_lsc[:, t + 1:] += 3.0
    arr2 = D.station_arrays(later_pos, step, lat, lon, later_lsc)
    x2, _ = D.model_input(arr2, nb_idx, nb_geom, 3, t, None)
    np.testing.assert_array_equal(x1, x2)
    assert x1.shape == (D.n_input_channels(), D.WINDOW)
    model = Pretrainer(D.n_input_channels(), d_model=16, n_layers=1, n_heads=2, dropout=0.0).eval()
    e1 = model.embed(torch.from_numpy(x1[None]))
    e2 = model.embed(torch.from_numpy(x2[None]))
    assert torch.equal(e1, e2) and e1.shape == (1, 32)


def test_mask_hides_only_the_target():
    pos, step, lat, lon, lsc = _arrays()
    arr = D.station_arrays(pos, step, lat, lon, lsc)
    nb_idx, nb_geom = D.neighbours(lat, lon)
    mask = np.zeros(D.WINDOW, dtype=bool)
    mask[40:60] = True
    x, tgt = D.model_input(arr, nb_idx, nb_geom, 3, 1100, mask)
    x0, _ = D.model_input(arr, nb_idx, nb_geom, 3, 1100, None)
    assert (x[:D.N_STATION_CH, 40:60] == 0).all() and (x[D.N_STATION_CH, 40:60] == 1).all()
    assert (x[D.N_STATION_CH, :40] == 0).all()
    np.testing.assert_array_equal(x[D.N_STATION_CH + 1:], x0[D.N_STATION_CH + 1:])   # neighbours untouched
    np.testing.assert_array_equal(x[:D.N_STATION_CH, :40], tgt[:, :40])


def test_span_targets_restart_at_each_span():
    ch = np.zeros((D.N_STATION_CH, 10), dtype=np.float32)
    ch[0] = 1.0
    ch[5] = 1.0
    ch[5, 3] = 0.0                                        # an undefined day inside the first span
    mask = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0], dtype=bool)
    y, w = D.span_targets(ch, mask)
    assert list(y[0]) == [0, 1, 2, 2, 0, 0, 1, 2, 0, 0]
    assert list(w) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]


def test_spans_cover_about_the_share():
    rng = np.random.default_rng(0)
    shares = [D.spans_mask(rng).mean() for _ in range(200)]
    assert 0.14 <= np.mean(shares) <= 0.25


def test_model_shapes_and_loss():
    model = Pretrainer(D.n_input_channels(), d_model=16, n_layers=1, n_heads=2)
    x = torch.randn(4, D.n_input_channels(), D.WINDOW)
    y = model(x)
    assert y.shape == (4, 3, D.WINDOW)
    w = torch.zeros(4, D.WINDOW)
    w[:, 10:20] = 1
    assert masked_mse(y, y.detach(), w).item() == 0.0


def test_pretrain_refuses_validation_years(tmp_path):
    assert pretrain.main(["--out", str(tmp_path), "--last-end", "2014-01-01"]) == 2


def test_fold_exclusion_drops_every_window_touching_the_fold():
    pos, step, lat, lon, lsc = _arrays()
    arr = D.station_arrays(pos, step, lat, lon, lsc)
    a, b = 1000, 1100
    pairs = pretrain.build_pairs(arr, [3], 900, 1250, excluded=(a, b))
    ends = [t for _, t in pairs]
    assert ends and all(t < a or t - D.WINDOW + 1 > b for t in ends)
    assert any(t < a for t in ends) and any(t > b for t in ends)


def test_recon_error_uses_no_later_day():
    from gnss_forecasting.deep import recon
    pos, step, lat, lon, lsc = _arrays()
    arr = D.station_arrays(pos, step, lat, lon, lsc)
    nb_idx, nb_geom = D.neighbours(lat, lon)
    t = 1100
    model = Pretrainer(D.n_input_channels(), d_model=16, n_layers=1, n_heads=2, dropout=0.0).eval()
    e1 = recon.errors(model, arr, nb_idx, nb_geom, [(3, t)], "cpu", 8, 0)
    later = pos.copy()
    later[:, t + 1:] += 100.0
    arr2 = D.station_arrays(later, step, lat, lon, lsc)
    e2 = recon.errors(model, arr2, nb_idx, nb_geom, [(3, t)], "cpu", 8, 0)
    assert np.isfinite(e1[0]) and e1[0] == e2[0]
    ds = recon.Last(arr, nb_idx, nb_geom, [(3, t)])
    x, _, w, _ = ds[0]
    assert (x[D.N_STATION_CH, -recon.RECON_DAYS:] == 1).all() and (x[D.N_STATION_CH, :-recon.RECON_DAYS] == 0).all()
    assert w[:-recon.RECON_DAYS].sum() == 0


def test_normal_plan_has_a_shared_model_and_a_fine_tune_per_area_and_fold(tmp_path):
    from gnss_forecasting.deep import normal_runs
    runs = normal_runs.plan(["west", "eaf"], tmp_path, tmp_path / "c.npz", tmp_path / "s.npz", 2)
    assert len(runs) == 5 * 3
    ft = [r for r in runs if r["name"] == "west" and r["fold"] == 2011][0]
    assert "--init" in ft["args"] and str(tmp_path / "2011" / "shared" / "best.pt") in ft["args"]
    assert ft["args"][ft["args"].index("--exclude-year") + 1] == "2011"


def test_lstm_has_the_same_interface_and_checkpoint_round_trip():
    from gnss_forecasting.deep.model import LSTMPretrainer, make
    cfg = {"arch": "lstm", "in_ch": D.n_input_channels(), "d_model": 16, "layers": 2, "heads": 4, "dropout": 0.1}
    m = make(cfg, dropout=0.0).eval()
    assert isinstance(m, LSTMPretrainer)
    x = torch.randn(3, D.n_input_channels(), D.WINDOW)
    assert m(x).shape == (3, 3, D.WINDOW)
    m2 = make(cfg, dropout=0.0).eval()
    m2.load_state_dict(m.state_dict())
    assert torch.allclose(m(x), m2(x))
    assert isinstance(make({k: v for k, v in cfg.items() if k != "arch"}), Pretrainer)


def test_quiet_windows_exclude_days_around_events():
    import datetime as dt
    from gnss_forecasting.deep.quiet import BIG_BEFORE, QUIET_AFTER, quiet_windows
    days = [dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(1200)]
    lat, lon = np.array([39.0, 39.0]), np.array([30.0, 40.0])        # the second station is far away
    cat = [{"day": days[600], "mag": 4.2, "lat": 39.2, "lon": 30.1},
           {"day": days[300], "mag": 5.3, "lat": 39.1, "lon": 29.9},
           {"day": days[900], "mag": 3.9, "lat": 39.0, "lon": 30.0}]
    w = 128
    q = quiet_windows(cat, lat, lon, days, w, n_known=1200)
    assert q[1, : 1200 - QUIET_AFTER].all() and not q[:, 1200 - QUIET_AFTER:].any()
    assert not q[0, 600 - QUIET_AFTER: 600 + w].any()                 # the M4.2 in the window or just after it
    assert not q[0, 300 - QUIET_AFTER: 300 + w + BIG_BEFORE].any()    # the M5.3 and the year after it
    assert q[0, 300 + w + BIG_BEFORE + 200] and q[0, 880]             # an M3.9 does not count
