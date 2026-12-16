"""M7 - read-only check of the `final_model` run (proposal P7-11).

    python -m src.final_check            # checks the real store, writes docs/final_check.md

It changes nothing in the store. (src/mlflow_check.py was not edited, because it
is already pushed and verified in M6; this is a separate file with the same style.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.evaluate import STAY_METRIC_NAMES, TRIAGE_METRIC_NAMES
from src.export_artifacts import ARTIFACT_NAMES
from src.mlflow_check import (EXPERIMENT_NAME, PROJECT_ROOT, REQUIRED_PARAMS, REQUIRED_TAGS,
                              default_tracking_uri, list_artifact_names)

EXPECTED_CHILDREN = 9          # 6 baselines + 3 ablation variants
LOCK_PATH = PROJECT_ROOT / "artifacts" / "test_eval_lock.json"


def check_final(client: MlflowClient, prefix: str = "test_",
                experiment_name: str = EXPERIMENT_NAME, lock_path: Path | None = None) -> dict:
    """Return a report dict. 'problems' lists everything that is missing or wrong."""
    problems, notes = [], []
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return {"run_id": None, "problems": [f"experiment {experiment_name} not found"], "notes": []}
    runs = client.search_runs([exp.experiment_id],
                              filter_string="attributes.run_name = 'final_model'",
                              max_results=100)
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    if len(parents) != 1:
        problems.append(f"expected exactly 1 final_model run, found {len(parents)}")
    if not parents:
        return {"run_id": None, "problems": problems, "notes": notes}
    run = parents[0]
    run_id = run.info.run_id

    tags = run.data.tags
    for name in REQUIRED_TAGS:
        if name not in tags:
            problems.append(f"missing tag {name}")
    if tags.get("stage") != "final":
        problems.append(f"stage tag is {tags.get('stage')!r}, expected 'final'")
    missing_params = [p for p in REQUIRED_PARAMS if p not in run.data.params]
    if missing_params:
        problems.append(f"missing params {missing_params}")
    expected_metrics = [prefix + n for n in TRIAGE_METRIC_NAMES + STAY_METRIC_NAMES]
    missing_metrics = [m for m in expected_metrics if m not in run.data.metrics]
    if missing_metrics:
        problems.append(f"missing metrics {missing_metrics}")
    history = client.get_metric_history(run_id, "train_loss")
    if not history:
        problems.append("no per-epoch train_loss history")
    else:
        notes.append(f"train_loss history: {len(history)} epochs")

    children = client.search_runs([exp.experiment_id],
                                  filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
                                  max_results=100)
    names = sorted(c.info.run_name for c in children)
    if len(children) != EXPECTED_CHILDREN:
        problems.append(f"expected {EXPECTED_CHILDREN} nested runs, found {len(children)}")
    if any(not n.startswith(prefix) for n in names):
        problems.append(f"nested run names do not all start with {prefix}: {names}")
    notes.append("nested runs: " + ", ".join(names))

    found = {Path(p).name for p in list_artifact_names(client, run_id)}
    missing_artifacts = sorted(set(ARTIFACT_NAMES) - found)
    if missing_artifacts:
        problems.append(f"missing artifacts {missing_artifacts}")

    try:   # MLflow 3 stores the model as a separate 'logged model'
        models = mlflow.search_logged_models(experiment_ids=[exp.experiment_id],
                                             output_format="list")
        mine = [m for m in models if getattr(m, "source_run_id", None) == run_id]
        if mine:
            notes.append(f"logged model: {mine[0].model_id}")
        else:
            problems.append("no logged MLflow model belongs to this run")
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        notes.append(f"logged-model query not possible here: {exc!r}")

    if lock_path is not None:
        lock = json.loads(Path(lock_path).read_text(encoding="utf-8")) if Path(lock_path).exists() else None
        if lock is None:
            problems.append("lock file missing")
        elif lock.get("status") != "complete" or lock.get("mlflow_run_id") != run_id:
            problems.append(f"lock file does not match this run: {lock}")
        else:
            notes.append(f"lock file ok (date {lock.get('date_utc')})")
    return {"run_id": run_id, "problems": problems, "notes": notes,
            "n_params": len(run.data.params), "n_metrics": len(run.data.metrics)}


def to_markdown(rep: dict) -> str:
    lines = ["# final_model store check", "", f"- run ID: `{rep['run_id']}`", ""]
    lines.append("## Problems" if rep["problems"] else "## Problems: none")
    lines += [f"- {p}" for p in rep["problems"]]
    lines += ["", "## Notes"] + [f"- {n}" for n in rep["notes"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    argparse.ArgumentParser(description="Read-only check of the final_model run").parse_args()
    uri = default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    rep = check_final(MlflowClient(tracking_uri=uri), "test_", lock_path=LOCK_PATH)
    text = to_markdown(rep)
    (PROJECT_ROOT / "docs" / "final_check.md").write_text(text, encoding="utf-8")
    print(text)
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
