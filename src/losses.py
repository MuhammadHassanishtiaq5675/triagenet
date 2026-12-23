"""src/losses.py - loss pieces of the multi-task network (master 9.1).

total loss = CrossEntropy(logits, y, class_weights) + lambda * Huber(stay_pred, stay_z)
NaN stays (CL-01) are IGNORED by the stay loss (P4-1).
"""
import numpy as np
import torch
import torch.nn.functional as F


def class_weights(y, power, n_classes=3):
    """w_c = (N / (K * n_c)) ** power. power=0 -> all ones, power=1 -> fully balanced (P4-2)."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(float)
    n = counts.sum()
    w = (n / (n_classes * np.maximum(counts, 1.0))) ** power
    return torch.as_tensor(w, dtype=torch.float32)


def masked_huber(pred, target_z, delta=1.0):
    """Huber loss over rows whose target is not NaN. No valid row -> loss 0 (P4-1)."""
    valid = ~torch.isnan(target_z)
    if not bool(valid.any()):
        return pred.sum() * 0.0          # keeps the graph, gradient is exactly 0
    return F.huber_loss(pred[valid], target_z[valid], delta=delta)


def total_loss(logits, stay_pred, y, z, weights, lam, use_triage=True, use_stay=True, delta=1.0):
    """Returns (total_tensor, ce_value, huber_value).

    multitask : CE + lam * Huber
    triage_only: CE            (lambda = 0)
    stay_only : Huber          (no triage loss)
    """
    if not (use_triage or use_stay):
        raise ValueError("at least one of use_triage / use_stay must be True")
    zero = logits.sum() * 0.0
    ce = F.cross_entropy(logits, y, weight=weights) if use_triage else zero
    hub = masked_huber(stay_pred, z, delta) if use_stay else zero
    if use_triage and use_stay:
        total = ce + lam * hub
    elif use_triage:
        total = ce
    else:
        total = hub
    return total, float(ce.detach()), float(hub.detach())