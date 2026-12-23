"""M7 - export the final model so that the web app needs nothing but files.

Covers proposals P7-9 and P7-10:
    * model.pt (state_dict only) + model_config.json + model_info.json
    * a safe loader (torch.load with weights_only=True)
    * upload to MLflow with the helpers of src/mlflow_artifacts.py and copy the
      files back into the repo's artifacts/ folder with a SHA-256 check
    * a round-trip check: exported files give the same predictions as memory
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

from src.mlflow_artifacts import copy_back, log_final_files, log_pytorch_model, verify_same
from src.model import MultiTaskNet
from src.preprocess import transform
from src.train import predict

logger = logging.getLogger(__name__)

# Files the web app loads from artifacts/ (no MLflow, no CSV).
APP_FILES = ["model.pt", "model_config.json", "preprocessor.joblib",
             "feature_schema.json", "model_info.json"]

# Everything the final_model run must hold (master 11.3 + model_info.json).
ARTIFACT_NAMES = APP_FILES + [
    "confusion_matrix.png", "stay_pred_vs_true.png", "classification_report.txt",
    "best_params.json", "optuna_history.png", "optuna_param_importance.png",
    "optuna_parallel.png", "requirements.txt",
]


class LoggedModel(nn.Module):
    """Wrapper used ONLY for the MLflow logged model.

    MLflow needs one output array, but MultiTaskNet returns two things.
    Output columns: [p_normal, p_urgent, p_critical, stay_z].
    """

    def __init__(self, net: MultiTaskNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        logits, stay_z = self.net(x)
        return torch.cat([torch.softmax(logits, dim=1), stay_z.reshape(-1, 1)], dim=1)


def write_json(path: Path, obj: dict) -> Path:
    path = Path(path)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_model_files(model: MultiTaskNet, out_dir: Path) -> dict:
    """model.pt = state_dict only (no pickled code); config = constructor arguments."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    write_json(out_dir / "model_config.json", model.get_config())
    return {"model.pt": out_dir / "model.pt",
            "model_config.json": out_dir / "model_config.json"}


def load_model_for_inference(directory: Path) -> MultiTaskNet:
    """Load OUR OWN exported model safely (weights_only=True, CPU, eval mode)."""
    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    model = MultiTaskNet(**config)
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def finite_only(metrics: dict) -> dict:
    """Keep only finite numbers (JSON and MLflow dislike NaN)."""
    return {k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}


def upload_to_mlflow(client, run_id: str, files: dict, model, input_example,
                     output_example):
    """Log all files + the MLflow model (signature + input example) to the run."""
    names = log_final_files(client, run_id, files, required=list(files))
    model_info = log_pytorch_model(LoggedModel(model).eval(), run_id,
                                   input_example, output_example)
    return names, model_info


def copy_to_repo(client, run_id: str, repo_artifacts_dir: Path) -> dict:
    """Copy the app files from MLflow into artifacts/ and prove they are identical."""
    repo_artifacts_dir = Path(repo_artifacts_dir)
    repo_artifacts_dir.mkdir(parents=True, exist_ok=True)
    checksums = copy_back(client, run_id, repo_artifacts_dir, names=APP_FILES)
    same = verify_same(client, run_id, repo_artifacts_dir, names=APP_FILES)
    bad = [name for name, ok in same.items() if not ok]
    if bad:
        raise RuntimeError(f"repo files differ from logged files: {bad}")
    return checksums


def roundtrip_check(artifacts_dir: Path, eval_df, probs_expected, z_expected,
                    atol: float = 1e-6) -> bool:
    """Exported files (preprocessor + model) must give the in-memory predictions."""
    artifacts_dir = Path(artifacts_dir)
    pre = joblib.load(artifacts_dir / "preprocessor.joblib")
    model = load_model_for_inference(artifacts_dir)
    probs, z = predict(model, transform(pre, eval_df))
    ok_probs = np.allclose(np.asarray(probs), np.asarray(probs_expected), atol=atol)
    ok_z = np.allclose(np.asarray(z), np.asarray(z_expected), atol=atol)
    ok_cls = np.array_equal(np.asarray(probs).argmax(1), np.asarray(probs_expected).argmax(1))
    return bool(ok_probs and ok_z and ok_cls)


def preprocessor_type(path: Path):
    """Class name stored in a joblib file (used to compare with the committed one)."""
    path = Path(path)
    if not path.exists():
        return None
    return type(joblib.load(path)).__name__
