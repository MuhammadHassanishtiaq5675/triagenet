"""Tests for src/mlflow_sync.py — local temp store -> local temp store (no network)."""
import pytest
from mlflow.tracking import MlflowClient

from src import mlflow_sync as ms


def make_source(tmp_path):
    uri = "sqlite:///" + (tmp_path / "src.db").as_posix()
    c = MlflowClient(tracking_uri=uri)
    exp = c.create_experiment("triagenet", artifact_location=(tmp_path / "a_src").as_posix())
    p = c.create_run(exp, tags={"stage": "tuning", "mlflow.runName": "optuna_study"})
    f = tmp_path / "best_params.json"
    f.write_text("{}")
    c.log_artifact(p.info.run_id, str(f))
    for i in range(2):
        ch = c.create_run(exp, tags={"stage": "tuning", "mlflow.runName": f"trial_{i}",
                                     "mlflow.parentRunId": p.info.run_id})
        c.log_param(ch.info.run_id, "lr", "0.01")
        for step in range(3):
            c.log_metric(ch.info.run_id, "val_loss", 1.0 / (step + 1), step=step)
        c.set_terminated(ch.info.run_id)
    c.set_terminated(p.info.run_id)
    return uri, c


def test_copy_keeps_hierarchy_params_and_metric_steps(tmp_path):
    src_uri, _ = make_source(tmp_path)
    dst_uri = "sqlite:///" + (tmp_path / "dst.db").as_posix()
    res = ms.sync(src_uri, dst_uri)
    assert res == {"copied": 3, "skipped": 0}
    dst = MlflowClient(tracking_uri=dst_uri)
    exp = dst.get_experiment_by_name("triagenet").experiment_id
    runs = dst.search_runs([exp])
    parent = [r for r in runs if r.info.run_name == "optuna_study"][0]
    kids = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
    assert len(kids) == 2 and kids[0].data.params["lr"] == "0.01"
    assert len(dst.get_metric_history(kids[0].info.run_id, "val_loss")) == 3
    assert any(a.path == "best_params.json" for a in dst.list_artifacts(parent.info.run_id))


def test_second_run_copies_nothing(tmp_path):
    src_uri, _ = make_source(tmp_path)
    dst_uri = "sqlite:///" + (tmp_path / "dst.db").as_posix()
    ms.sync(src_uri, dst_uri)
    assert ms.sync(src_uri, dst_uri) == {"copied": 0, "skipped": 3}


def test_source_is_not_modified(tmp_path):
    src_uri, c = make_source(tmp_path)
    before = len(c.search_runs([c.get_experiment_by_name("triagenet").experiment_id]))
    ms.sync(src_uri, "sqlite:///" + (tmp_path / "dst.db").as_posix())
    after = len(c.search_runs([c.get_experiment_by_name("triagenet").experiment_id]))
    assert before == after == 3


def test_plan_makes_no_destination(tmp_path):
    src_uri, c = make_source(tmp_path)
    runs = ms.source_runs(c, "triagenet", None)
    assert ms.plan(runs)["parents"] == 1 and ms.plan(runs)["children"] == 2
    assert not (tmp_path / "dst.db").exists()


@pytest.mark.parametrize("bad", [None, "", "http://x.mlflow", "ftp://x"])
def test_destination_must_be_https(bad):
    with pytest.raises(ValueError):
        ms.validate_dest_uri(bad)


def test_https_destination_accepted():
    assert ms.validate_dest_uri("https://dagshub.com/u/r.mlflow").startswith("https://")