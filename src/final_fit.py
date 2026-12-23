"""M7 - fixed-epoch training of the multi-task network (proposals P7-1 and P7-2).

Why a new file?
    src/train.py::train_model always needs a validation set for early stopping.
    For the FINAL model there is no validation set: we train on the whole 80 %
    pool for exactly `epochs` epochs, where `epochs` is the median best epoch
    of the CV folds (master 8.2, stored in artifacts/tuning/best_params.json).

Nothing here touches the test set. src/train.py stays unchanged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from src.losses import class_weights, total_loss
from src.model import MultiTaskNet
from src.nn_utils import make_loader, set_seed, to_tensors
from src.preprocess import STAY_COL, StayTransform, fit_all, transform
from src.search_space import PARAM_NAMES, build_cfg, validate_params

logger = logging.getLogger(__name__)


@dataclass
class FitResult:
    """What fit_fixed returns."""
    model: MultiTaskNet          # in eval mode
    history: dict                # per-epoch train_loss / train_ce / train_huber
    epochs_run: int


@dataclass
class PoolData:
    """The pool after preprocessing that was FITTED ON THE POOL ONLY."""
    pre: object                  # fitted sklearn preprocessor
    stay_tf: StayTransform       # fitted on the valid pool stays
    X: np.ndarray                # [N, 20] float32
    y: np.ndarray                # [N] int64 triage class ids
    z: np.ndarray                # [N] standardised log-stay (NaN allowed)
    minutes: np.ndarray          # [N] raw stay minutes (NaN allowed)


def _unpack_fit_all(res):
    """fit_all returns the fitted preprocessor and the fitted stay transform.

    We do not rely on their order: the StayTransform is found by its type.
    """
    if isinstance(res, dict):
        items = list(res.values())
    elif isinstance(res, (tuple, list)):
        items = list(res)
    else:
        items = list(vars(res).values())
    stay_tf = next((x for x in items if isinstance(x, StayTransform)), None)
    pre = next((x for x in items
                if not isinstance(x, StayTransform) and hasattr(x, "transform")), None)
    if stay_tf is None or pre is None:
        raise RuntimeError("fit_all() did not return (preprocessor, StayTransform)")
    return pre, stay_tf


def prepare_pool(pool, saturation_min_valid: int = 50) -> PoolData:
    """Fit preprocessing + stay transform on the GIVEN rows only (P7-2)."""
    pre, stay_tf = _unpack_fit_all(fit_all(pool, saturation_min_valid))
    X = transform(pre, pool)
    y = pool["triage_level"].to_numpy().astype(np.int64)
    minutes = pool[STAY_COL].to_numpy(dtype=float)
    z = np.asarray(stay_tf.transform(minutes), dtype=float)
    return PoolData(pre=pre, stay_tf=stay_tf, X=X, y=y, z=z, minutes=minutes)


def build_final_cfg(best: dict, nn_default: dict):
    """best_params.json + nn_default -> (training config, fixed epoch count)."""
    params = {name: best[name] for name in PARAM_NAMES}
    validate_params(params)                      # raises ValueError if out of range
    cfg = build_cfg(nn_default, params)
    return cfg, int(best["epochs"])


def fit_fixed(X, y, z, cfg: dict, epochs: int, seed: int,
              use_triage: bool = True, use_stay: bool = True) -> FitResult:
    """Train for exactly `epochs` epochs. No validation set, no early stopping."""
    set_seed(seed)                               # python, numpy, torch, 1 CPU thread
    X_t, y_t, z_t = to_tensors(X, y, z)
    loader = make_loader(X_t, y_t, z_t, int(cfg["batch_size"]), True, seed)
    model = MultiTaskNet(X.shape[1], hidden_dim=int(cfg["hidden_dim"]),
                         n_layers=int(cfg["n_layers"]), dropout=float(cfg["dropout"]))
    weights = torch.as_tensor(class_weights(y, float(cfg["class_weight_power"])),
                              dtype=torch.float32)
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                                  weight_decay=float(cfg["weight_decay"]))
    lam = float(cfg["lambda_stay"])
    delta = float(cfg.get("huber_delta", 1.0))
    history = {"train_loss": [], "train_ce": [], "train_huber": []}
    n_rows = len(y)

    for _ in range(int(epochs)):
        model.train()
        sum_total = sum_ce = sum_hu = 0.0
        for xb, yb, zb in loader:
            optimiser.zero_grad()
            logits, stay_pred = model(xb)
            loss, ce, hu = total_loss(logits, stay_pred, yb, zb, weights, lam,
                                      use_triage=use_triage, use_stay=use_stay,
                                      delta=delta)
            loss.backward()
            optimiser.step()
            k = len(yb)
            sum_total += float(loss.detach()) * k
            sum_ce += float(ce) * k
            sum_hu += float(hu) * k
        history["train_loss"].append(sum_total / n_rows)
        history["train_ce"].append(sum_ce / n_rows)
        history["train_huber"].append(sum_hu / n_rows)

    model.eval()
    logger.info("fixed-epoch fit done: %d epochs, last train loss %.4f",
                int(epochs), history["train_loss"][-1] if epochs else float("nan"))
    return FitResult(model=model, history=history, epochs_run=int(epochs))


def states_equal(model_a, model_b) -> bool:
    """True if two models have exactly the same weights (reproducibility check)."""
    sa, sb = model_a.state_dict(), model_b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
