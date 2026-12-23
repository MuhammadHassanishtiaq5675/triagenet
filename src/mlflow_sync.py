"""M6 (OPTIONAL, OFF by default): copy runs from the local MLflow store to a remote MLflow server.

Local stays the source of truth. Nothing is deleted or changed locally or remotely.
The remote address comes from the environment variable MLFLOW_SYNC_URI (e.g. a DagsHub address of
the form https://dagshub.com/<user>/<repo>.mlflow). Login uses the standard MLflow variables
MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD (a token). NEVER put them in code or in the repo.

Safe order:  1) python -m src.mlflow_sync --dry-run   (reads local only, no network)
             2) python -m src.mlflow_sync              (real copy; only after the user created the account)
Running it twice is safe: runs already copied are skipped (tag synced_from_run_id).
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "triagenet"
SYNC_TAG = "synced_from_run_id"


def local_uri() -> str:
    return "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()


def validate_dest_uri(uri: str | None) -> str:
    """Only HTTPS servers are allowed (instruction 11.9); sqlite is allowed for tests."""
    if not uri:
        raise ValueError("destination not set: export MLFLOW_SYNC_URI (see module docstring)")
    if uri.startswith("https://") or uri.startswith("sqlite:///"):
        return uri
    raise ValueError("destination must start with https:// (or sqlite:/// for tests)")


def source_runs(src: MlflowClient, experiment_name: str, stages: list[str] | None):
    exp = src.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"experiment '{experiment_name}' not found in the local store")
    runs, token = [], None
    while True:
        page = src.search_runs([exp.experiment_id], max_results=1000, page_token=token)
        runs.extend(page)
        token = page.token
        if not token:
            break
    if stages:
        runs = [r for r in runs if r.data.tags.get("stage") in stages]
    # parents first, then children (children need the new parent id)
    return sorted(runs, key=lambda r: 1 if r.data.tags.get("mlflow.parentRunId") else 0)


def plan(runs) -> dict:
    parents = [r for r in runs if not r.data.tags.get("mlflow.parentRunId")]
    return {"runs": len(runs), "parents": len(parents), "children": len(runs) - len(parents),
            "params": sum(len(r.data.params) for r in runs), "metric_keys": sum(len(r.data.metrics) for r in runs)}


def already_synced(dst: MlflowClient, exp_id: str, src_run_id: str) -> str | None:
    found = dst.search_runs([exp_id], filter_string=f"tags.{SYNC_TAG} = '{src_run_id}'", max_results=1)
    return found[0].info.run_id if found else None


def copy_run(src: MlflowClient, dst: MlflowClient, dst_exp: str, run, id_map: dict, with_artifacts: bool) -> str:
    tags = {k: v for k, v in run.data.tags.items() if k not in ("mlflow.user", "mlflow.source.name")}
    parent = run.data.tags.get("mlflow.parentRunId")
    if parent:
        if parent not in id_map:
            raise RuntimeError(f"parent {parent[:8]} of {run.info.run_id[:8]} was not copied")
        tags["mlflow.parentRunId"] = id_map[parent]
    tags[SYNC_TAG] = run.info.run_id
    new = dst.create_run(dst_exp, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name)
    nid = new.info.run_id
    metrics = []
    for key in run.data.metrics:  # full history keeps the step= curves
        metrics += [Metric(m.key, m.value, m.timestamp, m.step) for m in src.get_metric_history(run.info.run_id, key)]
    for i in range(0, len(metrics), 500):
        dst.log_batch(nid, metrics=metrics[i:i + 500])
    params = [Param(k, v) for k, v in run.data.params.items()]
    for i in range(0, len(params), 90):
        dst.log_batch(nid, params=params[i:i + 90])
    if with_artifacts:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                local = src.download_artifacts(run.info.run_id, "", tmp)
                if any(Path(local).iterdir()):
                    dst.log_artifacts(nid, local)
            except Exception as exc:  # artifact problems must not hide the copied numbers
                dst.set_tag(nid, "sync_artifact_error", str(exc)[:200])
    dst.set_terminated(nid, status=run.info.status, end_time=run.info.end_time)
    return nid


def sync(src_uri: str, dst_uri: str, stages: list[str] | None = None, with_artifacts: bool = True,
         experiment_name: str = EXPERIMENT_NAME) -> dict:
    src, dst = MlflowClient(tracking_uri=src_uri), MlflowClient(tracking_uri=dst_uri)
    runs = source_runs(src, experiment_name, stages)
    dexp = dst.get_experiment_by_name(experiment_name)
    dst_exp = dexp.experiment_id if dexp else dst.create_experiment(experiment_name)
    id_map, copied, skipped = {}, 0, 0
    for r in runs:
        existing = already_synced(dst, dst_exp, r.info.run_id)
        if existing:
            id_map[r.info.run_id] = existing
            skipped += 1
            continue
        id_map[r.info.run_id] = copy_run(src, dst, dst_exp, r, id_map, with_artifacts)
        copied += 1
    return {"copied": copied, "skipped": skipped}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="read local only; no network, nothing written")
    ap.add_argument("--stages", default="", help="comma list of stage tags, e.g. baselines,ablation,tuning")
    ap.add_argument("--no-artifacts", action="store_true")
    args = ap.parse_args()
    stages = [s for s in args.stages.split(",") if s] or None
    if args.dry_run:
        runs = source_runs(MlflowClient(tracking_uri=local_uri()), EXPERIMENT_NAME, stages)
        print("DRY RUN (nothing sent):", plan(runs))
        return 0
    dst = validate_dest_uri(os.environ.get("MLFLOW_SYNC_URI"))
    print("Sending to remote:", dst.split("//")[0] + "//" + dst.split("//")[1].split("/")[0])
    print(sync(local_uri(), dst, stages, not args.no_artifacts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())