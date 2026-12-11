import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cv import run_cv
from src.data import load_config
from src.losses import class_weights, total_loss
from src.preprocess import load_pool
from src.train import make_fit_predict, median_best_epoch, predict, train_model

CFG = {"lr": 0.01, "weight_decay": 0.0, "hidden_dim": 128, "n_layers": 2, "dropout": 0.0,
       "batch_size": 32, "lambda_stay": 1.0, "class_weight_power": 0.5,
       "max_epochs": 400, "patience": 400, "huber_delta": 1.0}


def tiny_data(n=32, d=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, 3, size=n), rng.normal(size=n)


def test_can_overfit_tiny_batch_triage():          # sanity check (instruction 10.10)
    X, y, z = tiny_data()
    res = train_model(X, y, z, X, y, z, CFG, 42, use_triage=True, use_stay=False)
    probs, _ = predict(res.model, X)
    assert (probs.argmax(axis=1) == y).mean() == 1.0
    assert res.history["train_loss"][-1] < res.history["train_loss"][0]


def test_can_overfit_tiny_batch_stay():
    X, y, z = tiny_data()
    res = train_model(X, y, z, X, y, z, CFG, 42, use_triage=False, use_stay=True)
    _, stay = predict(res.model, X)
    assert np.abs(stay - z).mean() < 0.25


def test_nan_stays_do_not_break_training():
    X, y, z = tiny_data()
    z = z.copy()
    z[:5] = np.nan
    res = train_model(X, y, z, X, y, z, dict(CFG, max_epochs=5), 42)
    assert all(math.isfinite(v) for v in res.history["train_loss"] + res.history["val_loss"])
    probs, stay = predict(res.model, X)
    assert np.isfinite(probs).all() and np.isfinite(stay).all()


def test_nan_in_features_is_rejected():
    X, y, z = tiny_data()
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        train_model(X, y, z, X, y, z, dict(CFG, max_epochs=2), 42)


def test_early_stopping_and_best_weights_restored():
    X, y, z = tiny_data(32, seed=1)
    Xv, yv, zv = tiny_data(32, seed=2)               # different random data -> val loss turns worse
    cfg = dict(CFG, patience=3, max_epochs=200)
    res = train_model(X, y, z, Xv, yv, zv, cfg, 42)
    assert res.stopped_early and res.epochs_run == res.best_epoch + 3
    w = class_weights(y, cfg["class_weight_power"])
    with torch.no_grad():
        logits, stay = res.model(torch.as_tensor(Xv, dtype=torch.float32))
        loss, _, _ = total_loss(logits, stay, torch.as_tensor(yv), torch.as_tensor(zv, dtype=torch.float32),
                                w, cfg["lambda_stay"])
    assert abs(float(loss) - min(res.history["val_loss"])) < 1e-5


def test_same_seed_same_result():
    X, y, z = tiny_data()
    cfg = dict(CFG, max_epochs=5)
    a = train_model(X, y, z, X, y, z, cfg, 42)
    b = train_model(X, y, z, X, y, z, cfg, 42)
    assert np.allclose(a.history["val_loss"], b.history["val_loss"], atol=1e-7)
    assert np.allclose(predict(a.model, X)[1], predict(b.model, X)[1], atol=1e-7)


def _fake_fold():
    X, y, z = tiny_data(60)
    return SimpleNamespace(fold=0, X_train=X[:40], y_train=y[:40], z_train=z[:40],
                           X_val=X[40:], y_val=y[40:], z_val=z[40:])


@pytest.mark.parametrize("use_triage,use_stay", [(True, False), (False, True), (True, True)])
def test_fit_predict_returns_only_requested_outputs(use_triage, use_stay):
    records = []
    out = make_fit_predict(dict(CFG, max_epochs=3, patience=3), 42, use_triage, use_stay, records)(_fake_fold())
    assert ("triage_pred" in out) == use_triage and ("stay_pred_z" in out) == use_stay
    if use_triage:
        assert out["triage_pred"].shape == (20,) and set(np.unique(out["triage_pred"])) <= {0, 1, 2}
    if use_stay:
        assert out["stay_pred_z"].shape == (20,)
    assert records[0]["best_epoch"] >= 1


def test_median_best_epoch():
    assert median_best_epoch([{"best_epoch": e} for e in (10, 30, 12, 50, 12)]) == 12


def test_run_cv_with_neural_net_smoke():           # real pool, 2 epochs only
    cfg = load_config()
    pool = load_pool(cfg)
    nn_cfg = dict(cfg["nn_default"], max_epochs=2, patience=2)
    res = run_cv(pool, make_fit_predict(nn_cfg, 42, True, True), 42, 5,
                 cfg["cleaning"]["saturation_min_valid"])
    assert len(res.fold_metrics) == 5
    assert "cv_macro_f1" in res.summary and math.isfinite(res.summary["cv_stay_mae_min"])