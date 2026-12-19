"""Prediction function of the TriageNet web app (module M8a, spec P8-2, Route A of P8-3).

predict(patient_dict) -> dict with triage level, probabilities and estimated ED stay.

Beginner view
-------------
1. The exported files in artifacts/ are loaded ONCE (cached).
2. The patient is validated (src/validation.py).
3. The SAME saved preprocessor as in training turns the patient into 20 numbers.
4. The model gives 3 class scores + 1 stay score.
5. softmax -> probabilities; the stay score -> minutes (expm1, never negative).

Two model back-ends (same numbers)
----------------------------------
* "onnx"  : artifacts/model.onnx + onnxruntime. Small. Used on Vercel (PyTorch is too
            big for a Vercel function: measured 519 MB for torch alone on Windows).
* "torch" : artifacts/model.pt + PyTorch. Used for training-side tests.
Default = "auto": onnx if model.onnx exists and onnxruntime is installed, else torch.
Force one with the environment variable TRIAGENET_BACKEND=onnx|torch.
model.onnx is converted from model.pt by src/export_onnx.py and a test proves that
both give the same numbers (difference < 1e-5).

Viva view
---------
* Same preprocessing code and same saved object as training (master 7.3).
* No MLflow, no CSV, no Optuna is imported here (master 11.4 / 13.5). torch is imported
  only inside the torch loader, so the ONNX route works on a machine without PyTorch.
* joblib files are pickle-based: we only load OUR OWN files from artifacts/.
* Values far outside the training range are NOT blocked (user decision): they get a
  soft warning. If the numbers are so absurd that no finite answer exists,
  PredictionError is raised (the API turns it into a friendly message).
* This module stores nothing and logs no patient values.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import joblib
import numpy as np

from src.preprocess import StayTransform, to_dataframe, transform
from src.validation import CATEGORY_LEVELS, validate_patient

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
CLASS_NAMES = ["Normal", "Urgent", "Critical"]          # class ids 0, 1, 2 (master 6.1)

# Exact wording of master 13.4 (the disclaimer in model_info.json uses a hyphen,
# so the app keeps its own constant with the em dash).
DISCLAIMER = ("Educational prototype — not for real clinical use. Trained on a small "
              "public dataset from two Korean emergency departments (KTAS), simplified "
              "to 3 levels.")


class InvalidInput(ValueError):
    """Raised by predict() when validation fails. .errors = [{'field','message'}]."""

    def __init__(self, errors):
        super().__init__("Invalid input")
        self.errors = errors


class PredictionError(RuntimeError):
    """The model could not compute a finite answer (e.g. absurdly huge numbers)."""


@dataclass
class Bundle:
    """Everything the app needs, loaded once."""
    run: Callable          # float32 [N, 20] -> (logits [N, 3], stay_z [N])
    backend: str           # "onnx" or "torch"
    pre: object
    stay_tf: StayTransform
    schema: dict
    info: dict


def _resolve_backend(d: Path, requested) -> str:
    requested = (requested or os.environ.get("TRIAGENET_BACKEND") or "auto").lower()
    if requested in ("onnx", "torch"):
        return requested
    if (d / "model.onnx").is_file():
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return "torch"
        return "onnx"
    return "torch"


def _load_onnx(d: Path) -> Callable:
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(d / "model.onnx"), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    fixed_batch = isinstance(sess.get_inputs()[0].shape[0], int)   # exporter without dynamic batch

    def run(x):
        if fixed_batch:
            outs = [sess.run(None, {name: x[i:i + 1]}) for i in range(len(x))]
            return (np.concatenate([o[0] for o in outs]),
                    np.concatenate([np.asarray(o[1]).reshape(-1) for o in outs]))
        logits, stay_z = sess.run(None, {name: x})
        return np.asarray(logits), np.asarray(stay_z).reshape(-1)
    return run


def _load_torch(d: Path) -> Callable:
    import torch
    from src.model import MultiTaskNet
    torch.set_num_threads(1)
    config = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
    model = MultiTaskNet(**config)
    state = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    def run(x):
        with torch.no_grad():
            logits, stay_z = model(torch.from_numpy(x))
        return logits.numpy(), stay_z.numpy().reshape(-1)
    return run


@lru_cache(maxsize=4)
def _load_bundle(directory: str, backend: str) -> Bundle:
    d = Path(directory)
    run = _load_onnx(d) if backend == "onnx" else _load_torch(d)
    pre = joblib.load(d / "preprocessor.joblib")
    schema = json.loads((d / "feature_schema.json").read_text(encoding="utf-8"))
    info = json.loads((d / "model_info.json").read_text(encoding="utf-8"))
    s = schema["stay"]
    stay_tf = StayTransform(mean=s["mean_log1p"], std=s["std_log1p"], n_valid=s["n_valid_stays"])
    logger.info("model bundle loaded (%s)", backend)
    return Bundle(run, backend, pre, stay_tf, schema, info)


def load_bundle(directory=None, backend=None) -> Bundle:
    """Load (or reuse) the bundle. directory=None -> the repo's artifacts/ folder."""
    d = Path(directory) if directory else ARTIFACTS_DIR
    return _load_bundle(str(d), _resolve_backend(d, backend))


def _softmax(logits: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        z = logits.astype(np.float64)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def _run_model(bundle: Bundle, rows: list):
    """Raw rows (list of dicts, None/NaN = missing) -> (probs [N,3], stay_z [N]).

    No validation here (tests use it to compare with the training code).
    """
    clean = [{k: (np.nan if v is None else v) for k, v in r.items()} for r in rows]
    x = transform(bundle.pre, to_dataframe(clean))
    logits, stay_z = bundle.run(x)
    return _softmax(np.asarray(logits)), np.asarray(stay_z, dtype=np.float64)


def predict(patient: dict, directory=None) -> dict:
    """Validate one patient and predict. Raises InvalidInput if validation fails."""
    bundle = load_bundle(directory)
    res = validate_patient(patient, bundle.schema["numeric_ranges_seen_in_training"])
    if not res.ok:
        raise InvalidInput(res.errors)
    try:
        probs, stay_z = _run_model(bundle, [res.cleaned])
        p = probs[0]
        minutes = float(bundle.stay_tf.inverse(stay_z[0]))
    except Exception as exc:
        # only the exception TYPE is logged, never the patient values
        logger.error("model could not compute: %s", type(exc).__name__)
        raise PredictionError("The model could not compute a result for these values.") from None
    if not (np.all(np.isfinite(p)) and np.isfinite(minutes)):
        raise PredictionError("The model could not compute a result for these values.")
    k = int(np.argmax(p))
    return {
        "triage_class": k,
        "triage_label": CLASS_NAMES[k],
        "probabilities": {name: float(p[i]) for i, name in enumerate(CLASS_NAMES)},
        "stay_minutes": int(round(minutes)),
        "stay_typical_error_min": int(round(bundle.info["stay_mae_min_for_app"])),
        "warnings": res.warnings,
        "out_of_range": res.out_of_range,
        "spo2_measured": res.spo2_measured,
        "model_version_date": bundle.info["model_version_date"],
    }


def get_app_info(directory=None) -> dict:
    """Facts for the 'Model & data' view. Every number comes from artifacts/model_info.json."""
    b = load_bundle(directory)
    info = b.info
    metrics = {k[len("test_"):] if k.startswith("test_") else k: v
               for k, v in info["metrics"].items()}
    return {
        "model_name": info["model_name"],
        "model_version_date": info["model_version_date"],
        "mlflow_run_id": info["mlflow_run_id"],
        "n_train_rows": info["n_train_rows"],
        "n_eval_rows": info["n_eval_rows"],
        "evaluation_set": info["evaluation_set"],
        "metrics": metrics,
        "macro_f1_ci": info["macro_f1_bootstrap_95ci"],
        "stay_mae_min": info["stay_mae_min_for_app"],
        "training_ranges": b.schema["numeric_ranges_seen_in_training"],
        "categories": {k: {str(c): label for c, label in v.items()}
                       for k, v in CATEGORY_LEVELS.items()},
        "inference_backend": b.backend,
        "disclaimer": DISCLAIMER,
    }
