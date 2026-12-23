import optuna
from optuna.distributions import CategoricalDistribution, IntDistribution
from optuna.trial import TrialState

from src.study_utils import (count_existing_trials, count_states, make_study, select_best,
                             storage_url)

optuna.logging.set_verbosity(optuna.logging.WARNING)
DIST = {"hidden_dim": CategoricalDistribution([32, 64, 128, 256]), "n_layers": IntDistribution(1, 3)}


def new_study(tmp_path, name="unit"):
    storage = storage_url(tmp_path / "o.db")
    return make_study(name, storage, 42), storage


def add(study, value, hidden, layers, state=TrialState.COMPLETE):
    params = {"hidden_dim": hidden, "n_layers": layers}
    if state == TrialState.COMPLETE:
        t = optuna.trial.create_trial(params=params, distributions=DIST, value=value)
    else:
        t = optuna.trial.create_trial(state=state, params=params, distributions=DIST,
                                      intermediate_values={0: value})
    study.add_trial(t)


def test_storage_url_is_sqlite():
    assert storage_url("x/y.db").startswith("sqlite:///")


def test_best_is_highest_value(tmp_path):
    study, _ = new_study(tmp_path)
    add(study, 0.60, 32, 1)
    add(study, 0.65, 256, 3)
    assert select_best(study).value == 0.65


def test_tie_within_tolerance_prefers_smaller_model(tmp_path):
    study, _ = new_study(tmp_path)
    add(study, 0.6200, 256, 3)
    add(study, 0.6195, 32, 1)          # only 0.0005 lower -> tie -> smaller model wins
    best = select_best(study)
    assert best.params["hidden_dim"] == 32


def test_no_tie_keeps_higher_even_if_bigger(tmp_path):
    study, _ = new_study(tmp_path)
    add(study, 0.64, 256, 3)
    add(study, 0.62, 32, 1)
    assert select_best(study).params["hidden_dim"] == 256


def test_pruned_trials_are_ignored_and_counted(tmp_path):
    study, _ = new_study(tmp_path)
    add(study, 0.60, 64, 2)
    add(study, 0.99, 64, 2, state=TrialState.PRUNED)
    assert select_best(study).value == 0.60
    counts = count_states(study)
    assert counts["COMPLETE"] == 1 and counts["PRUNED"] == 1


def test_existing_trials_counted(tmp_path):
    storage = storage_url(tmp_path / "o.db")
    assert count_existing_trials("fresh", storage) == 0
    study = make_study("fresh", storage, 42)
    add(study, 0.6, 64, 2)
    assert count_existing_trials("fresh", storage) == 1


def test_study_resumes_from_same_storage(tmp_path):
    study, storage = new_study(tmp_path, "resume")
    add(study, 0.6, 64, 2)
    again = make_study("resume", storage, 42)
    assert len(again.trials) == 1