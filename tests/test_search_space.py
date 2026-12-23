import optuna
import pytest

from src.search_space import (PARAM_NAMES, build_cfg, default_trial_params,
                              suggest_params, validate_params)

optuna.logging.set_verbosity(optuna.logging.WARNING)

NN = {"lr": 0.001, "weight_decay": 0.0001, "hidden_dim": 64, "n_layers": 2, "dropout": 0.2,
      "batch_size": 32, "lambda_stay": 1.0, "class_weight_power": 0.5,
      "max_epochs": 200, "patience": 20, "huber_delta": 1.0}


def test_param_names_match_master():
    assert set(PARAM_NAMES) == {"lr", "weight_decay", "hidden_dim", "n_layers", "dropout",
                                "batch_size", "lambda_stay", "class_weight_power"}


def test_suggested_values_stay_inside_ranges():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))

    def objective(trial):
        validate_params(suggest_params(trial))      # raises if outside a range
        return 0.0

    study.optimize(objective, n_trials=40)
    assert len(study.trials) == 40


def test_default_params_are_valid_and_equal_nn_default():
    params = default_trial_params(NN)
    assert params["hidden_dim"] == 64 and params["lr"] == 0.001


def test_validate_rejects_bad_values():
    good = default_trial_params(NN)
    with pytest.raises(ValueError):
        validate_params({**good, "lr": 1.0})
    with pytest.raises(ValueError):
        validate_params({**good, "hidden_dim": 100})
    missing = dict(good)
    del missing["dropout"]
    with pytest.raises(ValueError):
        validate_params(missing)


def test_build_cfg_keeps_fixed_values_and_overrides_tuned():
    params = {**default_trial_params(NN), "hidden_dim": 128, "lr": 0.005}
    cfg = build_cfg(NN, params)
    assert cfg["hidden_dim"] == 128 and cfg["lr"] == 0.005
    assert cfg["max_epochs"] == 200 and cfg["patience"] == 20 and cfg["huber_delta"] == 1.0
    assert isinstance(cfg["n_layers"], int) and isinstance(cfg["dropout"], float)