"""Tests for src/mlflow_check.py — use a TEMP store, never the real mlflow.db."""
import mlflow
from mlflow.tracking import MlflowClient

from src import mlflow_check as mc


def build_store(tmp_path, n_trials=3, drop_param=None, drop_tag=None):
    uri = "sqlite:///" + (tmp_path / "t.db").as_posix()
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment("triagenet", artifact_location=(tmp_path / "art").as_posix())
    tags = {"git_commit": "abc1234", "seed": "42", "dataset": "kaggle_ktas"}

    def mk(name, stage, parent=None, extra=None):
        t = dict(tags, stage=stage, **(extra or {}))
        t["mlflow.runName"] = name
        if drop_tag and name == "trial_1":
            t.pop(drop_tag, None)
        if parent:
            t["mlflow.parentRunId"] = parent
        return client.create_run(exp, tags=t)

    parent = mk("optuna_study", "tuning")
    for i in range(n_trials):
        c = mk(f"trial_{i}", "tuning", parent.info.run_id, {"optuna_state": "COMPLETE"})
        for p in mc.REQUIRED_PARAMS:
            if p == drop_param and i == 1:
                continue
            client.log_param(c.info.run_id, p, 1)
        for m in mc.TRIAL_METRICS:
            client.log_metric(c.info.run_id, m, 0.5)
    return client, parent


def test_complete_small_store_reports_expected_differences(tmp_path):
    client, _ = build_store(tmp_path)
    rep = mc.check_store(client)
    text = " ".join(rep["problems"])
    assert rep["n_runs"] == 4
    # tiny fake store is not the real one: counts must be flagged, not hidden
    assert "expected 50 children" in text
    assert "missing params" not in text and "missing metrics" not in text


def test_missing_param_is_flagged(tmp_path):
    client, _ = build_store(tmp_path, drop_param="dropout")
    text = " ".join(mc.check_store(client)["problems"])
    assert "trial_1: missing params ['dropout']" in text


def test_missing_tag_is_flagged(tmp_path):
    client, _ = build_store(tmp_path, drop_tag="git_commit")
    text = " ".join(mc.check_store(client)["problems"])
    assert "missing tags ['git_commit']" in text


def test_missing_experiment_is_reported(tmp_path):
    client = MlflowClient(tracking_uri="sqlite:///" + (tmp_path / "e.db").as_posix())
    rep = mc.check_store(client)
    assert "not found" in rep["problems"][0]


def test_markdown_contains_problem_section(tmp_path):
    client, _ = build_store(tmp_path)
    md = mc.to_markdown(mc.check_store(client))
    assert "## Problems" in md and "git_commit tag values" in md