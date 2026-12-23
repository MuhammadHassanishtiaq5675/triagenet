"""Tests for src/final_fit.py (M7, P7-1 / P7-2). Uses only the pool, never the test rows."""
import numpy as np
import pytest

from src.data import load_config
from src.final_fit import (FitResult, _unpack_fit_all, build_final_cfg, fit_fixed,
                           prepare_pool, states_equal)
from src.preprocess import StayTransform, load_pool
from src.train import predict

CFG = {"lr": 0.01, "weight_decay": 0.0, "hidden_dim": 64, "n_layers": 1, "dropout": 0.0,
       "batch_size": 32, "lambda_stay": 1.0, "class_weight_power": 0.0, "huber_delta": 1.0}


def _toy(n=64, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.integers(0, 3, n).astype(np.int64)
    z = rng.normal(size=n)
    z[:3] = np.nan                                   # NaN stays must be ignored
    return X, y, z


def test_trains_exactly_the_given_number_of_epochs():
    X, y, z = _toy()
    result = fit_fixed(X, y, z, CFG, epochs=5, seed=42)
    assert isinstance(result, FitResult)
    assert result.epochs_run == 5
    assert len(result.history["train_loss"]) == 5
    assert np.all(np.isfinite(result.history["train_loss"]))


def test_same_seed_same_weights_other_seed_other_weights():
    X, y, z = _toy()
    a = fit_fixed(X, y, z, CFG, 4, seed=42)
    b = fit_fixed(X, y, z, CFG, 4, seed=42)
    c = fit_fixed(X, y, z, CFG, 4, seed=7)
    assert states_equal(a.model, b.model)
    assert not states_equal(a.model, c.model)


def test_can_overfit_a_tiny_batch():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(32, 8)).astype(np.float32)
    y = rng.integers(0, 3, 32).astype(np.int64)
    z = rng.normal(size=32)
    result = fit_fixed(X, y, z, CFG, epochs=400, seed=42, use_stay=False)
    probs, _ = predict(result.model, X)
    assert (np.asarray(probs).argmax(1) == y).mean() >= 0.9


def test_stay_only_variant_runs():
    X, y, z = _toy()
    result = fit_fixed(X, y, z, CFG, 3, seed=42, use_triage=False, use_stay=True)
    assert np.all(np.isfinite(result.history["train_loss"]))


def test_unpack_fit_all_finds_objects_by_type():
    class Pre:
        def transform(self, x):
            return x
    stay = StayTransform()
    for container in [(Pre(), stay), (stay, Pre()), {"a": stay, "b": Pre()}]:
        pre, got = _unpack_fit_all(container)
        assert got is stay and isinstance(pre, Pre)
    with pytest.raises(RuntimeError):
        _unpack_fit_all((Pre(),))


def test_build_final_cfg_uses_best_params():
    import json
    from src.final_train import BEST_PARAMS_PATH
    best = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    cfg, epochs = build_final_cfg(best, load_config()["nn_default"])
    assert epochs == 8 and cfg["hidden_dim"] == 64 and cfg["n_layers"] == 1
    bad = dict(best, hidden_dim=7)
    with pytest.raises(ValueError):
        build_final_cfg(bad, load_config()["nn_default"])


def test_prepare_pool_fits_on_given_rows_only():
    pool = load_pool(load_config()).iloc[:300]
    data = prepare_pool(pool, 50)
    assert data.X.shape == (300, 20)
    assert not np.isnan(data.X).any()
    assert set(np.unique(data.y)) <= {0, 1, 2}
    valid = np.isfinite(data.minutes)
    assert data.stay_tf.n_valid == int(valid.sum())
