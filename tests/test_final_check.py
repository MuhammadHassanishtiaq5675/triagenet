"""Tests for src/final_check.py (M7, P7-11). Temporary stores only."""
from mlflow.tracking import MlflowClient

from src.data import load_config
from src.final_check import check_final, to_markdown
from src.final_train import EXPECTED_ABLATION_EPOCHS, dry_run, read_best_params
from src.preprocess import load_pool
from src.tracking import setup_mlflow


def test_empty_store_reports_missing_final_model(tmp_path):
    setup_mlflow(db_path=tmp_path / "m.db", artifact_dir=tmp_path / "art")
    rep = check_final(MlflowClient())
    assert rep["run_id"] is None
    assert any("found 0" in p for p in rep["problems"])
    assert "Problems" in to_markdown(rep)


def test_dry_run_store_passes_the_check_and_wrong_prefix_fails():
    config = load_config()
    summary = dry_run(config, load_pool(config).iloc[:200], read_best_params(),
                      EXPECTED_ABLATION_EPOCHS)
    client = MlflowClient()                       # the temporary store of the dry run
    rep = check_final(client, prefix="pool_")
    assert rep["run_id"] == summary["run_id"]
    assert rep["problems"] == []
    assert rep["n_params"] >= 10
    wrong = check_final(client, prefix="test_")   # same store, wrong metric prefix
    assert any("missing metrics" in p for p in wrong["problems"])
