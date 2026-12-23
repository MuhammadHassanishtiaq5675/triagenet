"""src/tracking.py - small MLflow helper (M3: basic local logging only).

Online MLflow, UI screenshots and artifacts are M6. Every run gets the tags
git_commit, seed, dataset, stage (master Section 11.1).
"""
import logging
import math
import subprocess
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "triagenet"


def git_commit():
    """Current commit hash; '+dirty' if tracked files have uncommitted changes (P3-8)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+dirty" if status else "")
    except Exception:  # git missing or not a repo: say so honestly
        return "unknown"


def setup_mlflow(experiment=EXPERIMENT, db_path=None, artifact_dir=None):
    """Point MLflow at the local SQLite store and select the experiment."""
    db = Path(db_path) if db_path else ROOT / "mlflow.db"
    art = Path(artifact_dir) if artifact_dir else ROOT / "mlartifacts"
    mlflow.set_tracking_uri("sqlite:///" + db.as_posix())
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=art.as_uri())
    mlflow.set_experiment(experiment)
    return mlflow.get_tracking_uri()


def run_tags(stage, seed):
    return {"git_commit": git_commit(), "seed": str(seed),
            "dataset": "kaggle_ktas", "stage": stage}


def start_stage_run(stage, seed):
    """Parent run, e.g. 'baselines'. Use as: with start_stage_run(...) as parent:"""
    return mlflow.start_run(run_name=stage, tags=run_tags(stage, seed))


def log_child_run(name, stage, seed, params, metrics):
    """One nested run (one model) inside the active parent run. Returns its run id.

    NaN / infinite metrics are skipped so the UI never shows broken numbers.
    """
    with mlflow.start_run(run_name=name, nested=True, tags=run_tags(stage, seed)) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        clean = {k: float(v) for k, v in metrics.items()
                 if v is not None and math.isfinite(float(v))}
        mlflow.log_metrics(clean)
        return run.info.run_id