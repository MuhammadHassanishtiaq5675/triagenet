"""src/train.py - training loop with early stopping for the multi-task network.

train_model() trains ONE model on ONE fold. make_fit_predict() wraps it so that
src/cv.py (run_cv) can call it fold by fold. The test set never enters here.
"""
import logging
import math
from dataclasses import dataclass

import numpy as np
import torch

from src.losses import class_weights, total_loss
from src.model import MultiTaskNet
from src.nn_utils import make_loader, set_seed, to_tensors

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    model: MultiTaskNet      # weights of the BEST epoch (P4-4)
    history: dict            # {"train_loss": [...], "val_loss": [...]} one value per epoch
    best_epoch: int          # 1-based epoch with the lowest validation loss
    epochs_run: int
    stopped_early: bool


def train_model(X_train, y_train, z_train, X_val, y_val, z_val, cfg, seed,
                use_triage=True, use_stay=True):
    """Train with AdamW, stop when val loss has not improved for cfg['patience'] epochs."""
    set_seed(seed)
    Xt, yt, zt = to_tensors(X_train, y_train, z_train)
    Xv, yv, zv = to_tensors(X_val, y_val, z_val)
    if not (torch.isfinite(Xt).all() and torch.isfinite(Xv).all()):
        raise ValueError("X contains NaN/inf: preprocessing must remove them before training")

    model = MultiTaskNet(Xt.shape[1], cfg["hidden_dim"], cfg["n_layers"], cfg["dropout"])
    weights = class_weights(y_train, cfg["class_weight_power"])
    loader = make_loader(Xt, yt, zt, cfg["batch_size"], True, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lam, delta = cfg["lambda_stay"], cfg.get("huber_delta", 1.0)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, best_epoch, wait, stopped = math.inf, None, 0, 0, False

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb, zb in loader:
            opt.zero_grad()
            logits, stay = model(xb)
            loss, _, _ = total_loss(logits, stay, yb, zb, weights, lam, use_triage, use_stay, delta)
            loss.backward()
            opt.step()
            running += float(loss.detach()) * len(xb)
            seen += len(xb)
        train_loss = running / seen

        model.eval()
        with torch.no_grad():
            logits, stay = model(Xv)
            val_loss, _, _ = total_loss(logits, stay, yv, zv, weights, lam, use_triage, use_stay, delta)
        val_loss = float(val_loss)

        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise FloatingPointError(
                f"loss is NaN/inf at epoch {epoch}: check input scaling, then lower the learning rate")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-9:                      # improved
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                stopped = True
                break

    model.load_state_dict(best_state)                       # go back to the best epoch
    model.eval()
    return TrainResult(model, history, best_epoch, len(history["val_loss"]), stopped)


def predict(model, X):
    """Returns (class probabilities [N, 3], stay in standardised log scale [N])."""
    model.eval()
    with torch.no_grad():
        logits, stay_z = model(torch.as_tensor(np.asarray(X, dtype=np.float32)))
    return torch.softmax(logits, dim=1).numpy(), stay_z.numpy()


def median_best_epoch(fold_records):
    """Median of the best epochs over folds = 'epochs' for M5/M7 (P4-5)."""
    return int(round(float(np.median([r["best_epoch"] for r in fold_records]))))


def make_fit_predict(cfg, seed, use_triage=True, use_stay=True, records=None):
    """Adapter for src.cv.run_cv: fit_predict(fold) -> {'triage_pred', 'stay_pred_z'}.

    records (optional list) collects best_epoch and loss history of every fold.
    """
    def fit_predict(fold):
        res = train_model(fold.X_train, fold.y_train, fold.z_train,
                          fold.X_val, fold.y_val, fold.z_val, cfg, seed, use_triage, use_stay)
        probs, stay_z = predict(res.model, fold.X_val)
        if records is not None:
            records.append({"fold": fold.fold, "best_epoch": res.best_epoch,
                            "epochs_run": res.epochs_run, "history": res.history})
        out = {}
        if use_triage:
            out["triage_pred"] = probs.argmax(axis=1)
        if use_stay:
            out["stay_pred_z"] = stay_z
        return out
    return fit_predict