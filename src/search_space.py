"""src/search_space.py - the 8 hyper-parameters Optuna may change (master Section 10.2).

Everything else (max_epochs, patience, huber_delta) stays fixed at the nn_default values (P5-12).
"""

SEARCH_SPACE = {
    "lr": ("float_log", 1e-4, 1e-2),
    "weight_decay": ("float_log", 1e-6, 1e-2),
    "hidden_dim": ("categorical", [32, 64, 128, 256]),
    "n_layers": ("int", 1, 3),
    "dropout": ("float", 0.0, 0.5),
    "batch_size": ("categorical", [16, 32, 64]),
    "lambda_stay": ("float_log", 0.05, 5.0),
    "class_weight_power": ("float", 0.0, 1.0),
}
PARAM_NAMES = list(SEARCH_SPACE)
INT_PARAMS = ("hidden_dim", "n_layers", "batch_size")


def suggest_params(trial):
    """Ask Optuna for one value per hyper-parameter (called once per trial)."""
    params = {}
    for name, spec in SEARCH_SPACE.items():
        kind = spec[0]
        if kind == "float_log":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        else:
            params[name] = trial.suggest_categorical(name, spec[1])
    return params


def validate_params(params):
    """Raise ValueError if a value is missing, unknown or outside the master ranges."""
    extra = set(params) - set(SEARCH_SPACE)
    if extra:
        raise ValueError(f"unknown hyper-parameter(s): {sorted(extra)}")
    for name, spec in SEARCH_SPACE.items():
        if name not in params:
            raise ValueError(f"missing hyper-parameter: {name}")
        value = params[name]
        if spec[0] == "categorical":
            if value not in spec[1]:
                raise ValueError(f"{name}={value} not in {spec[1]}")
        elif not (spec[1] <= value <= spec[2]):
            raise ValueError(f"{name}={value} outside [{spec[1]}, {spec[2]}]")
    return params


def default_trial_params(nn_default):
    """The 8 tuned values of the default config (becomes trial 0, P5-1)."""
    return validate_params({name: nn_default[name] for name in PARAM_NAMES})


def build_cfg(nn_default, params):
    """Full training config = fixed values from nn_default + the 8 tuned values."""
    cfg = dict(nn_default)
    cfg.update(validate_params(dict(params)))
    for name in INT_PARAMS:
        cfg[name] = int(cfg[name])
    for name in PARAM_NAMES:
        if name not in INT_PARAMS:
            cfg[name] = float(cfg[name])
    return cfg