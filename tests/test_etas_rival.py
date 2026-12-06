import datetime as dt

import numpy as np
import pytest

from gnss_forecasting import etas_rival as R
from gnss_forecasting.score import RIVALS, SCATTER, STRAIN, Z


def _etas(n_days=400, start=dt.date(2009, 1, 1), cells=("r01c01", "r01c02")):
    rng = np.random.default_rng(0)
    days = np.array([str(start + dt.timedelta(days=k)) for k in range(n_days)])
    bg = np.repeat(rng.uniform(1e-4, 1e-2, (len(cells), 1)), n_days, axis=1)
    return {"cells": np.array(cells), "days": days, "expected_background": bg,
            "expected": bg + rng.exponential(1e-3, (len(cells), n_days))}


def test_etas_features_use_day_d_only_and_refuse_validation_labels():
    e = _etas()
    issue = [dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(300)]
    a = R.etas_features(e, ["r01c02", "r09c09"], issue)
    assert np.isnan(a[1]).all()                                        # a cell outside the ETAS grid
    later = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e.items()}
    later["expected"][:, 101:] *= 50.0                                 # change every day after issue day 100
    b = R.etas_features(later, ["r01c02", "r09c09"], issue)
    assert np.array_equal(a[0, :101], b[0, :101]) and not np.array_equal(a[0, 101:], b[0, 101:])
    assert np.allclose(a[0, :, 1], np.log10(e["expected_background"][1, 0]))
    with pytest.raises(ValueError):
        R.etas_features(_etas(n_days=1900), ["r01c01"], issue)        # labels reaching 2014


def test_shift_cells_moves_only_the_given_columns_by_at_least_a_year():
    x = np.arange(3 * 1000 * 4, dtype=float).reshape(3, 1000, 4)
    s = R.shift_cells(x, [1, 2], np.random.default_rng(0))
    assert np.array_equal(s[..., [0, 3]], x[..., [0, 3]])
    for c in range(3):
        k = int(np.where(x[c, :, 1] == s[c, 0, 1])[0][0])             # where day 0 came from
        assert R.MIN_SHIFT <= (1000 - k) % 1000 <= 1000 - R.MIN_SHIFT


def _synthetic(seed=1, n_cells=25):
    rng = np.random.default_rng(seed)
    names = Z + STRAIN + ["n_gnss"] + SCATTER + RIVALS + R.ETAS_NAMES
    dd = np.array([dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(0, 1812)])
    x = rng.normal(size=(n_cells, len(dd), len(names)))
    p = 1 / (1 + np.exp(-(-6 + 1.2 * x[..., names.index("etas_trig")])))
    y = (rng.random(p.shape) < p).astype(np.int8)
    x[:, :200, names.index("zH30")] = np.nan                            # GNSS undefined early on
    return x, y, names, dd


def test_evaluate_finds_a_planted_etas_signal_and_the_nulls_run():
    x, y, names, dd = _synthetic()
    r = R.evaluate(x, y, names, dd, ("rivals", "etas", "rivals_etas"))
    assert r["etas"]["auc"] > 0.7 and abs(r["rivals"]["auc"] - 0.5) < 0.1
    a = R.evaluate(x, y, names, dd, ("rivals",), need_gnss=False)
    assert a["cell_days"] > r["cell_days"]
    R._DATA.update(x=x, y=y, names=names, dd=dd, gcols=[names.index(n) for n in Z + STRAIN + SCATTER + ["n_gnss"]],
                   ecol=names.index("etas_trig"))
    n = R._null_run(1)
    assert n["etas_shift"]["etas"] < r["etas"]["auc"] - 0.1          # shifting the planted signal destroys it
    assert set(n["gnss_shift"]) == {"rivals_etas_trig", "rivals_etas_trig_gnss", "rivals_etas", "rivals_etas_gnss"}
    assert set(n["etas_shift"]) == set(R.ETAS_SHIFTED)
    st = R.null_stats([0.5, 0.6, 0.7], 0.65)
    assert st["share_null_ge_real"] == round(1 / 3, 3)


def test_model_designs_take_the_right_columns():
    x, y, names, dd = _synthetic(n_cells=2)
    flat = x.reshape(-1, len(names))[:10]
    n = {m: R.model_design(flat, names, m).shape[1] for m in R.MODELS}
    assert n["etas_trig"] == 1 and n["etas"] == 2
    assert n["rivals_etas_trig"] == n["rivals"] + 1 and n["rivals_etas"] == n["rivals"] + 2
    assert n["rivals_etas_trig_gnss"] == n["both"] + 1 and n["rivals_etas_gnss"] == n["both"] + 2
    assert np.array_equal(R.model_design(flat, names, "etas_trig")[:, 0], flat[:, names.index("etas_trig")])


def test_main_writes_a_summary_with_nulls_and_refuses_to_overwrite(tmp_path):
    from gnss_forecasting import protocol as P
    rng = np.random.default_rng(5)
    days = [dt.date(2009, 1, 1) + dt.timedelta(days=k) for k in range(1826)]
    split = np.array([P.split_of(d) for d in days])
    cells = np.array(["r01c01", "r01c02", "r02c01", "r02c02", "r09c09"])
    names = Z + STRAIN + ["n_gnss"] + SCATTER + RIVALS
    X = rng.normal(size=(len(cells), len(days), len(names))).astype(np.float32)
    y = (rng.random((len(cells), len(days))) < 0.02).astype(np.int8)
    y[:, split != "train"] = -1
    np.savez(tmp_path / "features.npz", cells=cells, days=np.array([str(d) for d in days]), names=np.array(names), X=X)
    (tmp_path / "labels").mkdir()
    np.savez(tmp_path / "labels" / "labels.npz", cells=cells, days=np.array([str(d) for d in days]), split=split,
             y_main=y, y_all=y)
    (tmp_path / "etas").mkdir()
    e = _etas(n_days=1826, cells=tuple(cells[:4]))
    np.savez(tmp_path / "etas" / "labels.npz", **e)
    argv = ["--features", str(tmp_path / "features.npz"), "--labels", str(tmp_path / "labels"),
            "--etas", str(tmp_path / "etas"), "--out", str(tmp_path / "out"), "--null-runs", "2"]
    assert R.main(argv) == 0
    import json
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["cells"] == 4 and len(s["nulls"]["runs"]) == 2
    assert "rivals_etas_trig_gnss_minus_rivals_etas_trig" in s["nulls"]["gnss_shift"]
    assert s["real"]["y_main"]["all_rows"]["cell_days"] >= s["real"]["y_main"]["gnss_rows"]["cell_days"] > 0
    assert R.main(argv) == 2
