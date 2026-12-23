"""src/evaluate.py - metrics with the exact names of master Section 9.4.

Triage metrics use class ids 0 = Normal, 1 = Urgent, 2 = Critical.
Stay metrics take the TRUE stay in minutes (NaN allowed, rule CL-01) and the
model's prediction in z-score space (the space the network and Ridge/GB train in).
"""
import numpy as np
from sklearn.metrics import f1_score

CLASSES = [0, 1, 2]
CRITICAL, NORMAL = 2, 0
NAN = float("nan")

TRIAGE_METRIC_NAMES = ["triage_accuracy", "macro_f1", "balanced_accuracy", "critical_recall",
                       "critical_precision", "critical_missed_as_normal"]
STAY_METRIC_NAMES = ["stay_mae_min", "stay_rmse_min", "stay_r2_log"]


def triage_metrics(y_true, y_pred):
    """The 6 triage metrics for one set of predictions (one CV fold or the test set)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    accuracy = float((y_true == y_pred).mean())
    # zero_division=0: a class that is never predicted gets F1 = 0 (still counts in the mean of 3)
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))

    # balanced accuracy = mean recall over the classes that really occur in y_true
    recalls = [((y_pred == c) & (y_true == c)).sum() / (y_true == c).sum()
               for c in CLASSES if (y_true == c).any()]
    balanced = float(np.mean(recalls))

    tp = int(((y_true == CRITICAL) & (y_pred == CRITICAL)).sum())
    n_true_crit = int((y_true == CRITICAL).sum())
    n_pred_crit = int((y_pred == CRITICAL).sum())
    recall = tp / n_true_crit if n_true_crit else NAN          # P3-9
    precision = tp / n_pred_crit if n_pred_crit else 0.0       # P3-9
    missed = int(((y_true == CRITICAL) & (y_pred == NORMAL)).sum())  # worst error

    return {"triage_accuracy": accuracy, "macro_f1": macro_f1, "balanced_accuracy": balanced,
            "critical_recall": float(recall), "critical_precision": float(precision),
            "critical_missed_as_normal": float(missed)}


def stay_metrics(minutes_true, z_pred, stay_tf):
    """The 3 stay metrics. Rows with NaN true stay (CL-01) are ignored.

    stay_tf is the fitted StayTransform (its mean/std come from TRAIN rows only).
    """
    t = np.asarray(minutes_true, dtype=float).ravel()
    z = np.asarray(z_pred, dtype=float).ravel()
    ok = ~np.isnan(t) & ~np.isnan(z)
    if ok.sum() == 0:
        return {name: NAN for name in STAY_METRIC_NAMES}

    pred_min = stay_tf.inverse(z[ok])          # expm1, clipped at 0 (never negative minutes)
    err = pred_min - t[ok]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    true_log = np.log1p(t[ok])
    pred_log = z[ok] * stay_tf.std + stay_tf.mean   # P3-10: unclipped log prediction
    ss_res = float(np.sum((true_log - pred_log) ** 2))
    ss_tot = float(np.sum((true_log - true_log.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else NAN
    return {"stay_mae_min": mae, "stay_rmse_min": rmse, "stay_r2_log": float(r2)}


def with_prefix(metrics, prefix):
    """{'macro_f1': 0.7} -> {'cv_macro_f1': 0.7} (prefix cv_ or test_)."""
    return {prefix + k: v for k, v in metrics.items()}


def summarize(fold_metrics, prefix="cv_"):
    """List of per-fold metric dicts -> mean and std (P3-9: ddof=0) with prefix."""
    keys = []
    for m in fold_metrics:
        for k in m:
            if k not in keys:
                keys.append(k)
    out = {}
    for k in keys:
        vals = np.array([m.get(k, NAN) for m in fold_metrics], dtype=float)
        if np.all(np.isnan(vals)):
            mean = std = NAN
        else:
            mean, std = float(np.nanmean(vals)), float(np.nanstd(vals))
        out[prefix + k] = mean
        out[prefix + k + "_std"] = std
    return out