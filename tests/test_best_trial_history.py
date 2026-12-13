"""Tests for the helper functions of src/best_trial_history.py (temp files / temp store only)."""
import json

import pytest
from mlflow.tracking import MlflowClient

from src import best_trial_history as bh

PARAMS = {"lr": 0.0075, "weight_decay": 0.0038, "hidden_dim": 64, "n_layers": 1, "dropout": 0.16,
          "batch_size": 64, "lambda_stay": 0.26, "class_weight_power": 0.28}


def test_read_flat_and_nested_best_params(tmp_path):
    flat = tmp_path / "a.json"
    flat.write_text(json.dumps({**PARAMS, "epochs": 8, "trial_number": 5}))
    nested = tmp_path / "b.json"
    nested.write_text(json.dumps({"params": PARAMS, "trial": 5}))
    for f in (flat, nested):
        p, trial, _ = bh.read_best_params(f)
        assert p == PARAMS and trial == 5


def test_missing_key_is_reported(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"lr": 0.1}))
    with pytest.raises(KeyError, match="weight_decay"):
        bh.read_best_params(f)


def test_trial_number_may_be_absent(tmp_path):
    f = tmp_path / "d.json"
    f.write_text(json.dumps(PARAMS))
    assert bh.read_best_params(f)[1] is None


def test_build_cfg_overrides_only_tuned_values():
    cfg = bh.build_nn_cfg({"lr": 1, "max_epochs": 200, "patience": 20, "hidden_dim": 32}, PARAMS)
    assert cfg["lr"] == 0.0075 and cfg["hidden_dim"] == 64 and cfg["max_epochs"] == 200 and cfg["patience"] == 20


def test_params_match_detects_difference():
    run_params = {k: str(v) for k, v in PARAMS.items()}
    assert bh.params_match(run_params, PARAMS) == []
    run_params["dropout"] = "0.5"
    assert "dropout" in bh.params_match(run_params, PARAMS)[0]


def test_compare_scores_match_and_mismatch():
    rows = bh.compare_scores({"cv_macro_f1": 0.6375}, {"cv_macro_f1": 0.6375, "cv_critical_recall": 0.5})
    assert rows[0]["match"] is True and rows[1]["match"] is False  # stored value absent -> not a match
    assert bh.compare_scores({"cv_macro_f1": 0.6}, {"cv_macro_f1": 0.61})[0]["match"] is False


def test_find_trial_run_exactly_one(tmp_path):
    c = MlflowClient(tracking_uri="sqlite:///" + (tmp_path / "t.db").as_posix())
    exp = c.create_experiment("triagenet", artifact_location=(tmp_path / "a").as_posix())
    c.create_run(exp, tags={"stage": "tuning", "mlflow.runName": "trial_5"})
    c.create_run(exp, tags={"stage": "tuning", "mlflow.runName": "trial_6"})
    assert bh.find_trial_run(c, "triagenet", 5).data.tags["mlflow.runName"] == "trial_5"
    with pytest.raises(ValueError, match="found 0"):
        bh.find_trial_run(c, "triagenet", 9)


def test_plot_history_writes_png(tmp_path):
    out = tmp_path / "c.png"
    bh.plot_history({"train_loss": [1, 0.8, 0.7], "val_loss": [1.1, 0.9, 0.85]}, out, "t")
    assert out.stat().st_size > 1000