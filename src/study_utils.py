"""src/study_utils.py - create/resume the Optuna study and pick the best trial.

Study storage is a SQLite file so an interrupted study can be resumed (P5-4).
"""
import logging
from pathlib import Path

import optuna
from optuna.trial import TrialState

from src.data import ROOT

logger = logging.getLogger(__name__)

STUDY_NAME = "triagenet_mtl"
TIE_TOLERANCE = 0.001                      # P5-8
FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)


def storage_url(db_path=None):
    """sqlite URL anchored to the project root (same idea as the MLflow store, P3-8)."""
    db = Path(db_path) if db_path else ROOT / "optuna.db"
    return "sqlite:///" + db.as_posix()


def count_existing_trials(study_name, storage):
    """Number of trials already stored for this study name (0 if the study is new)."""
    try:
        return len(optuna.load_study(study_name=study_name, storage=storage).trials)
    except KeyError:
        return 0


def make_study(study_name, storage, seed=42, pruner=None):
    """Create the study, or load it if it exists (resume).

    Fresh study: TPESampler(seed=42) exactly as in the master. On resume the sampler seed is
    seed + number of existing trials, otherwise the random start-up trials would repeat the
    configurations that were already tried (N5-a).
    """
    n_existing = count_existing_trials(study_name, storage)
    sampler = optuna.samplers.TPESampler(seed=seed + n_existing)
    if pruner is None:
        pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    return optuna.create_study(study_name=study_name, storage=storage, direction="maximize",
                               sampler=sampler, pruner=pruner, load_if_exists=True)


def count_finished(study):
    return sum(1 for t in study.trials if t.state in FINISHED)


def count_states(study):
    counts = {s.name: 0 for s in TrialState}
    for t in study.trials:
        counts[t.state.name] += 1
    return counts


def model_size(params):
    """Simple size measure for the tie-break: hidden units x layers."""
    return int(params["hidden_dim"]) * int(params["n_layers"])


def select_best(study, tolerance=TIE_TOLERANCE):
    """Best trial = highest mean cv_macro_f1 (COMPLETE trials only).

    Trials within `tolerance` of the top score count as tied; among them the smaller model
    wins (P5-8). The test set is never involved.
    """
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    if not complete:
        raise ValueError("no COMPLETE trial in the study")
    top = max(t.value for t in complete)
    tied = [t for t in complete if t.value > top - tolerance]
    return min(tied, key=lambda t: (model_size(t.params), -t.value, t.number))


def trial_rows(study):
    """One plain dict per trial, used by the report."""
    rows = []
    for t in study.trials:
        dur = t.duration.total_seconds() if t.duration is not None else float("nan")
        rows.append({"trial": t.number, "state": t.state.name, "value": t.value,
                     "epochs": t.user_attrs.get("epochs"),
                     "run_id": t.user_attrs.get("mlflow_run_id"),
                     "seconds": dur, "summary": t.user_attrs.get("summary", {}), **t.params})
    return rows