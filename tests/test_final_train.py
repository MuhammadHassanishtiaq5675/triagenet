"""Tests for src/final_train.py (M7, P7-3 / P7-10).

Everything runs in temporary folders. The real mlflow.db, optuna.db, artifacts/ and
docs/ are never written, and the test rows are never read.
"""
import argparse
import hashlib
import json

import pytest
from mlflow.tracking import MlflowClient

from src import final_train
from src.data import ROOT, load_config
from src.final_train import (EXPECTED_ABLATION_EPOCHS, LockError, check_lock, dry_run,
                             read_best_params, repro_check, run_final, write_lock)
from src.preprocess import load_pool


def _boom(*args, **kwargs):
    raise AssertionError("the test rows must not be read here")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def test_check_lock_blocks_second_evaluation_and_override_keeps_old_lock(tmp_path):
    lock = tmp_path / "test_eval_lock.json"
    assert check_lock(lock) is None                       # no lock -> allowed
    write_lock(lock, "complete", "RUN1")
    with pytest.raises(LockError):
        check_lock(lock)
    assert check_lock(lock, "crash after evaluation") == "crash after evaluation"
    assert (tmp_path / "test_eval_lock.previous.json").exists()


def test_final_needs_explicit_flag_and_respects_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(final_train, "load_test_rows", _boom)
    with pytest.raises(LockError):
        run_final(argparse.Namespace(yes_use_test_set=False, override_lock=None))
    lock = tmp_path / "lock.json"
    write_lock(lock, "complete", "RUN1")
    monkeypatch.setattr(final_train, "LOCK_PATH", lock)
    with pytest.raises(LockError):                         # stops before any data is read
        run_final(argparse.Namespace(yes_use_test_set=True, override_lock=None))


def test_dry_run_works_end_to_end_without_touching_test_rows_or_real_files(monkeypatch):
    monkeypatch.setattr(final_train, "load_test_rows", _boom)
    config = load_config()
    pool = load_pool(config).iloc[:200]
    real_db = ROOT / "mlflow.db"
    before = (_digest(real_db), _digest(ROOT / "artifacts" / "preprocessor.joblib"),
              (ROOT / "docs" / "results_final_test.md").exists())
    summary = dry_run(config, pool, read_best_params(), EXPECTED_ABLATION_EPOCHS)
    after = (_digest(real_db), _digest(ROOT / "artifacts" / "preprocessor.joblib"),
             (ROOT / "docs" / "results_final_test.md").exists())
    assert before == after
    assert summary["checks"] and all(summary["checks"].values())
    assert (summary["temp_folder"] / "docs" / "results_final_test.md").exists()
    run = MlflowClient().get_run(summary["run_id"])
    assert run.data.tags["stage"] == "final"
    assert {"lr", "batch_size", "hidden_dim", "n_layers", "dropout", "weight_decay",
            "lambda_stay", "class_weight_power", "epochs", "seed"} <= set(run.data.params)
    assert run.data.params["epochs"] == "8"
    assert "pool_macro_f1" in run.data.metrics          # dry run uses the pool_ prefix
    assert not any(k.startswith("test_") for k in run.data.metrics)
    names = [r["name"] for r in summary["records"]]
    assert names[0] == "multitask_tuned" and len(names) == 10


def test_repro_check_same_seed_same_weights():
    config = load_config()
    result = repro_check(config, load_pool(config).iloc[:200], read_best_params())
    assert result == {"same_weights": True, "same_history": True, "same_pool_predictions": True}


def test_best_params_are_the_recorded_trial_5():
    best = read_best_params()
    assert best["trial_number"] == 5 and best["epochs"] == 8
    assert json.dumps(sorted(EXPECTED_ABLATION_EPOCHS.values())) == "[11, 22, 24]"
