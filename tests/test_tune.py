import json

import mlflow
import optuna
import pytest
from mlflow.tracking import MlflowClient

from src.data import load_config
from src.preprocess import load_pool
from src.search_space import PARAM_NAMES, default_trial_params
from src.tune import Paths, run_study

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture(autouse=True)
def restore_mlflow():
    old = mlflow.get_tracking_uri()
    mlflow.end_run()
    yield
    mlflow.end_run()
    mlflow.set_tracking_uri(old)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    pool = load_pool(cfg).sample(n=160, random_state=0)          # small and fast
    nn = dict(cfg["nn_default"])
    nn.update(max_epochs=3, patience=2)
    nn.setdefault("huber_delta", 1.0)
    return pool, nn, cfg["cleaning"]["saturation_min_valid"]


def make_paths(tmp):
    return Paths(tmp / "optuna.db", tmp / "mlflow.db", tmp / "mlartifacts",
                 tmp / "best_params.json", tmp / "docs")


def child_runs(experiment, parent_id):
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    return client.search_runs([exp.experiment_id],
                              filter_string=f"tags.mlflow.parentRunId = '{parent_id}'")


def test_smoke_study_creates_nested_runs_and_best_params(setup, tmp_path):
    pool, nn, sat = setup
    paths = make_paths(tmp_path)
    res = run_study(pool, nn, 42, sat, n_trials=2, n_splits=2, paths=paths,
                    study_name="smoke", experiment="smoke_exp")
    study = res["study"]
    assert len(study.trials) == 2
    assert study.trials[0].params == default_trial_params(nn)        # trial 0 = default config
    runs = child_runs("smoke_exp", res["parent_run_id"])
    assert sorted(r.data.tags["mlflow.runName"] for r in runs) == ["trial_0", "trial_1"]
    for r in runs:
        for name in PARAM_NAMES + ["epochs", "seed"]:
            assert name in r.data.params
        assert "cv_macro_f1" in r.data.metrics
        assert r.data.tags["stage"] == "tuning" and "git_commit" in r.data.tags
    data = json.loads(paths.best_params.read_text(encoding="utf-8"))
    for key in PARAM_NAMES + ["epochs", "cv_macro_f1", "study_name", "trial_number", "seed"]:
        assert key in data


def test_pruned_trials_are_logged_without_crash(setup, tmp_path):
    pool, nn, sat = setup
    res = run_study(pool, nn, 42, sat, n_trials=2, n_splits=2, paths=make_paths(tmp_path),
                    study_name="pruned", experiment="pruned_exp",
                    pruner=optuna.pruners.ThresholdPruner(lower=2.0))   # always prunes
    assert [t.state.name for t in res["study"].trials] == ["PRUNED", "PRUNED"]
    assert res["best"] is None
    runs = child_runs("pruned_exp", res["parent_run_id"])
    assert len(runs) == 2 and all(r.data.tags["optuna_state"] == "PRUNED" for r in runs)


def test_resume_does_not_repeat_default_trial(setup, tmp_path):
    pool, nn, sat = setup
    paths = make_paths(tmp_path)
    kw = dict(n_splits=2, paths=paths, study_name="resume", experiment="resume_exp")
    run_study(pool, nn, 42, sat, n_trials=1, **kw)
    res = run_study(pool, nn, 42, sat, n_trials=2, **kw)
    assert len(res["study"].trials) == 2
    default = default_trial_params(nn)
    assert sum(1 for t in res["study"].trials if t.params == default) == 1
    res = run_study(pool, nn, 42, sat, n_trials=2, **kw)             # already 2 -> nothing new
    assert len(res["study"].trials) == 2