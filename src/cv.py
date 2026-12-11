"""src/cv.py - leakage-free 5-fold cross-validation runner.

For every fold the preprocessor and the stay transform are fitted on the TRAIN rows
only, then applied to the validation rows. Models (baselines now, neural network in
M4/M5) plug in as one function: fit_predict(fold) -> dict with 'triage_pred'
and/or 'stay_pred_z'. The test set never enters here: callers pass the POOL only.
"""
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.evaluate import stay_metrics, summarize, triage_metrics
from src.preprocess import STAY_COL, fit_all, transform

logger = logging.getLogger(__name__)


@dataclass
class FoldData:
    """Everything a model needs for one fold."""
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    z_train: np.ndarray      # standardised log-stay, NaN where stay is invalid (CL-01)
    X_val: np.ndarray
    y_val: np.ndarray
    z_val: np.ndarray
    minutes_val: np.ndarray  # true stay in minutes (NaN allowed), used for metrics
    stay_tf: Any             # StayTransform fitted on this fold's TRAIN rows


@dataclass
class CVResult:
    fold_metrics: list       # one metric dict per fold
    summary: dict            # cv_<metric> (mean) and cv_<metric>_std


def make_folds(y, n_splits=5, seed=42):
    """List of (train_positions, val_positions), stratified on triage_level."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def build_fold(pool, fold_no, train_idx, val_idx, saturation_min_valid=50):
    """Fit preprocessing on train rows only, transform both parts."""
    train_df, val_df = pool.iloc[train_idx], pool.iloc[val_idx]
    pre, stay_tf = fit_all(train_df, saturation_min_valid)      # <- fit on TRAIN only
    return FoldData(
        fold=fold_no, train_idx=train_idx, val_idx=val_idx,
        X_train=transform(pre, train_df), y_train=train_df["triage_level"].to_numpy(),
        z_train=stay_tf.transform(train_df[STAY_COL]),
        X_val=transform(pre, val_df), y_val=val_df["triage_level"].to_numpy(),
        z_val=stay_tf.transform(val_df[STAY_COL]),
        minutes_val=val_df[STAY_COL].to_numpy(dtype=float),
        stay_tf=stay_tf,
    )


def run_cv(pool, fit_predict, seed=42, n_splits=5, saturation_min_valid=50, after_fold=None):
    """Run k-fold CV on the pool. after_fold(k, metrics) is an optional hook (Optuna pruning in M5)."""
    y = pool["triage_level"].to_numpy()
    fold_metrics = []
    for k, (tr, va) in enumerate(make_folds(y, n_splits, seed)):
        fold = build_fold(pool, k, tr, va, saturation_min_valid)
        out = fit_predict(fold)
        metrics = {}
        if "triage_pred" in out:
            metrics.update(triage_metrics(fold.y_val, out["triage_pred"]))
        if "stay_pred_z" in out:
            metrics.update(stay_metrics(fold.minutes_val, out["stay_pred_z"], fold.stay_tf))
        fold_metrics.append(metrics)
        logger.info("fold %d done: %s", k, {m: round(v, 3) for m, v in metrics.items()})
        if after_fold is not None:
            after_fold(k, metrics)
    return CVResult(fold_metrics=fold_metrics, summary=summarize(fold_metrics, "cv_"))