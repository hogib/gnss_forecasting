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
