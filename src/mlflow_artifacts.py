"""M6: helpers for the final_model run (REQ-036, REQ-038). Used for real in M7.

1. log_final_files(...)  : upload the artifact table of master 11.3 to a run.
2. log_pytorch_model(...): log the PyTorch model with signature + input example.
3. copy_back(...)        : download the logged files into artifacts/ and compare checksums,
                           so that "repo files == files logged in MLflow" (master 11.4).
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

# Master 11.3 artifact table (file names). Optuna plots/best_params are already on the tuning run.
FINAL_FILES = ["model.pt", "model_config.json", "preprocessor.joblib", "feature_schema.json",
               "confusion_matrix.png", "stay_pred_vs_true.png", "classification_report.txt",
               "requirements.txt"]
ARTIFACT_DIR = "final_files"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log_final_files(client: MlflowClient, run_id: str, files: dict[str, Path],
                    artifact_dir: str = ARTIFACT_DIR, required: list[str] | None = None) -> list[str]:
    """Upload files (name -> local path). Missing required files raise an error (never hidden)."""
    required = FINAL_FILES if required is None else required
    missing = [n for n in required if n not in files or not Path(files[n]).is_file()]
    if missing:
        raise FileNotFoundError(f"cannot log final files, missing: {missing}")
    for name, path in files.items():
        p = Path(path)
        if p.name != name:  # keep the exact artifact name
            tmp = Path(tempfile.mkdtemp()) / name
            shutil.copy2(p, tmp)
            p = tmp
        client.log_artifact(run_id, str(p), artifact_dir)
    return sorted(files)


def log_pytorch_model(model, run_id: str, input_example, output_example, name: str = "model"):
    """Log the model with signature + input example (numpy arrays). Needs torch installed.

    Returns the MLflow ModelInfo. NOTE (MLflow 3): the model is stored as a separate "logged model"
    linked to the run, so it does NOT appear in client.list_artifacts(run_id). Use info.model_uri
    (or mlflow.models.get_model_info / mlflow.pytorch.load_model) to find and open it.
    """
    import mlflow.pytorch
    from mlflow.models import infer_signature

    signature = infer_signature(input_example, output_example)
    with mlflow.start_run(run_id=run_id):
        try:
            return mlflow.pytorch.log_model(model, name=name, signature=signature, input_example=input_example)
        except TypeError:  # older MLflow uses artifact_path
            return mlflow.pytorch.log_model(model, artifact_path=name, signature=signature,
                                            input_example=input_example)


def copy_back(client: MlflowClient, run_id: str, dest_dir: Path, names: list[str] | None = None,
              artifact_dir: str = ARTIFACT_DIR) -> dict[str, str]:
    """Download logged files into dest_dir. Returns {name: sha256}. Existing files are NOT overwritten
    silently: if the content differs, the old file is kept as <name>.previous (instruction 14.4)."""
    names = names or FINAL_FILES
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            got = Path(client.download_artifacts(run_id, f"{artifact_dir}/{n}", tmp))
            target = dest_dir / n
            if target.exists() and sha256_file(target) != sha256_file(got):
                shutil.copy2(target, dest_dir / (n + ".previous"))
            shutil.copy2(got, target)
            result[n] = sha256_file(target)
    return result


def verify_same(client: MlflowClient, run_id: str, repo_dir: Path, names: list[str] | None = None,
                artifact_dir: str = ARTIFACT_DIR) -> dict[str, bool]:
    """True per file if repo file == logged file (checksum)."""
    names = names or FINAL_FILES
    out: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            got = Path(client.download_artifacts(run_id, f"{artifact_dir}/{n}", tmp))
            f = Path(repo_dir) / n
            out[n] = f.is_file() and sha256_file(f) == sha256_file(got)
    return out