"""Prediction function of the TriageNet web app (module M8a, spec P8-2).

predict(patient_dict) -> dict with triage level, probabilities and estimated ED stay.

Beginner view
-------------
1. The 5 exported files in artifacts/ are loaded ONCE (cached).
2. The patient is validated (src/validation.py).
3. The SAME saved preprocessor as in training turns the patient into 20 numbers.
4. The PyTorch model gives 3 class scores + 1 stay score.
5. softmax -> probabilities; the stay score -> minutes (expm1, never negative).

Viva view
---------
* Same preprocessing code and same saved object as training (master 7.3):
  src/preprocess.py + artifacts/preprocessor.joblib.
* No MLflow, no CSV, no Optuna is imported here (master 11.4 / 13.5). That is why
  we do NOT import src/export_artifacts.py (it needs mlflow); the small loader
  below does the same as load_model_for_inference() (weights_only=True, CPU, eval).
* joblib files are pickle-based: we only load OUR OWN files from artifacts/.
* Values far outside the training range are NOT blocked (user decision): they get a
  soft warning. If the numbers are so absurd that the model cannot compute a finite
  answer, PredictionError is raised (the API turns it into a friendly message).
* This module stores nothing and logs no patient values. Saving to the database
  is a separate step (M8b, src/storage.py).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch

from src.model import MultiTaskNet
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
    model: MultiTaskNet
    pre: object
    stay_tf: StayTransform
    schema: dict
    info: dict


@lru_cache(maxsize=2)
def _load_bundle(directory: str) -> Bundle:
    d = Path(directory)
    torch.set_num_threads(1)
    config = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
    model = MultiTaskNet(**config)
    state = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    pre = joblib.load(d / "preprocessor.joblib")
    schema = json.loads((d / "feature_schema.json").read_text(encoding="utf-8"))
    info = json.loads((d / "model_info.json").read_text(encoding="utf-8"))
    s = schema["stay"]
    stay_tf = StayTransform(mean=s["mean_log1p"], std=s["std_log1p"], n_valid=s["n_valid_stays"])
    logger.info("model bundle loaded")
    return Bundle(model, pre, stay_tf, schema, info)


def load_bundle(directory=None) -> Bundle:
    """Load (or reuse) the bundle. directory=None -> the repo's artifacts/ folder."""
    return _load_bundle(str(Path(directory) if directory else ARTIFACTS_DIR))


def _run_model(bundle: Bundle, rows: list):
    """Raw rows (list of dicts, None/NaN = missing) -> (probs [N,3], stay_z [N]).

    No validation here (tests use it to compare with the training code).
    """
    clean = [{k: (np.nan if v is None else v) for k, v in r.items()} for r in rows]
    x = transform(bundle.pre, to_dataframe(clean))
    with torch.no_grad():
        logits, stay_z = bundle.model(torch.from_numpy(x))
        probs = torch.softmax(logits, dim=1)
    return probs.numpy(), stay_z.numpy()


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
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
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
        "disclaimer": DISCLAIMER,
    }
