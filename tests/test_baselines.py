from types import SimpleNamespace

import mlflow
import numpy as np
import pytest

from src.baselines import (make_stay_model, make_triage_model, stay_fit_predict,
                           triage_fit_predict)
from src.cv import make_folds, run_cv
from src.data import load_config
from src.preprocess import STAY_COL, StayTransform, load_pool
from src.tracking import log_child_run, setup_mlflow, start_stage_run


@pytest.fixture(scope="module")
def pool():
    return load_pool(load_config())


def test_triage_models_predict_valid_labels():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 5)), rng.integers(0, 3, 60)
    for name in ["majority", "logreg", "rf"]:
        model = make_triage_model(name).fit(X, y)
        pred = model.predict(X)
        assert pred.shape == (60,) and set(pred) <= {0, 1, 2}


def test_balanced_class_weights():
    assert make_triage_model("logreg").class_weight == "balanced"
    assert make_triage_model("rf").class_weight == "balanced"


def test_median_stay_predicts_train_median():
    model = make_stay_model("median_stay").fit(np.zeros((4, 2)), [1.0, 2.0, 3.0, 100.0])
    assert model.predict(np.zeros((1, 2)))[0] == pytest.approx(2.5)


def test_stay_fit_predict_ignores_nan_targets():
    rng = np.random.default_rng(1)
    fold = SimpleNamespace(X_train=rng.normal(size=(30, 4)), z_train=rng.normal(size=30),
                           X_val=rng.normal(size=(5, 4)))
    fold.z_train[:5] = np.nan
    for name in ["median_stay", "ridge", "gb_reg"]:
        out = stay_fit_predict(name)(fold)
        assert out["stay_pred_z"].shape == (5,) and not np.isnan(out["stay_pred_z"]).any()


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        make_triage_model("nope")
    with pytest.raises(ValueError):
        make_stay_model("nope")


def test_cv_folds_disjoint_complete_stratified(pool):
    y = pool["triage_level"].to_numpy()
    folds = make_folds(y, 5, 42)
    all_val = np.concatenate([va for _, va in folds])
    assert sorted(all_val) == list(range(len(pool)))          # every row validated exactly once
    for tr, va in folds:
        assert not set(tr) & set(va)
        assert 39 <= (y[va] == 2).sum() <= 40                 # 197 Critical / 5 folds


def test_cv_preprocessing_fitted_on_train_only(pool):
    seen = []
    run_cv(pool, lambda fold: seen.append(fold) or {}, seed=42, n_splits=5)
    assert len(seen) == 5
    for fold in seen:
        assert abs(fold.X_train[:, 0].mean()) < 1e-4          # Age scaled with TRAIN mean -> ~0
        assert abs(fold.X_val[:, 0].mean()) > 1e-6            # validation is NOT centred on itself
        assert np.nanmean(fold.z_train) == pytest.approx(0.0, abs=1e-6)
        ref = StayTransform().fit(pool.iloc[fold.train_idx][STAY_COL])
        assert fold.stay_tf.mean == pytest.approx(ref.mean)
        assert fold.stay_tf.std == pytest.approx(ref.std)


def test_run_cv_majority_baseline(pool):
    res = run_cv(pool, triage_fit_predict("majority"), seed=42, n_splits=5)
    assert res.summary["cv_critical_recall"] == 0.0
    assert res.summary["cv_macro_f1"] < 0.3
    assert "cv_stay_mae_min" not in res.summary


def test_run_cv_median_stay_baseline(pool):
    res = run_cv(pool, stay_fit_predict("median_stay"), seed=42, n_splits=5)
    assert res.summary["cv_stay_mae_min"] > 0
    assert "cv_macro_f1" not in res.summary


def test_tracking_nested_run(tmp_path):
    setup_mlflow(db_path=tmp_path / "t.db", artifact_dir=tmp_path / "art")
    with start_stage_run("baselines", 42) as parent:
        rid = log_child_run("majority", "baselines", 42, {"model": "majority"},
                            {"cv_macro_f1": 0.2, "cv_bad": float("nan")})
    run = mlflow.MlflowClient().get_run(rid)
    assert run.data.tags["stage"] == "baselines" and run.data.tags["seed"] == "42"
    assert run.data.tags["dataset"] == "kaggle_ktas" and "git_commit" in run.data.tags
    assert run.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert run.data.metrics["cv_macro_f1"] == pytest.approx(0.2)
    assert "cv_bad" not in run.data.metrics
    assert run.data.params["model"] == "majority"