"""M6: read-only check of the real MLflow store (REQ-032, 033, 034, 026).

What it does (in simple words):
  1. Opens the MLflow store (SQLite file) in READ-ONLY style (only reads, never writes).
  2. Looks at the parent runs (baselines, ablation, optuna_study) and their child runs.
  3. Checks that the params, metrics and tags required by the master file exist.
  4. Writes a short report to docs/mlflow_check.md. Missing items are listed, not hidden.

Run:  python -m src.mlflow_check
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "triagenet"

# Master 11.3: the 10 parameter names every trial/final run must have.
REQUIRED_PARAMS = ["lr", "batch_size", "hidden_dim", "n_layers", "dropout",
                   "weight_decay", "lambda_stay", "class_weight_power", "epochs", "seed"]
# Master 10.1: metrics logged per trial.
TRIAL_METRICS = ["cv_macro_f1", "cv_critical_recall", "cv_stay_mae_min", "cv_triage_accuracy"]
# Master 11.1: tags on every run.
REQUIRED_TAGS = ["git_commit", "seed", "dataset", "stage"]
# Expected children per parent run name (master 11.2 + project facts).
EXPECTED_CHILDREN = {"baselines": 6, "ablation": 3, "optuna_study": 50}
EXPECTED_STATES = {"COMPLETE": 22, "PRUNED": 28}  # real study result, M5
EXPECTED_PARENT_FILES = ["best_params.json"]       # plus 3 PNG plots (checked by count)
PARENT_PNG_COUNT = 3


def default_tracking_uri() -> str:
    """SQLite store in the project root (same file as P3-8)."""
    return "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()


def list_artifact_names(client: MlflowClient, run_id: str, path: str | None = None) -> list[str]:
    """All artifact file paths of a run (looks inside sub-folders too)."""
    names: list[str] = []
    for info in client.list_artifacts(run_id, path):
        if info.is_dir:
            names.extend(list_artifact_names(client, run_id, info.path))
        else:
            names.append(info.path)
    return names


def fetch_all_runs(client: MlflowClient, experiment_id: str):
    """Read every run of the experiment (page by page)."""
    runs, token = [], None
    while True:
        page = client.search_runs([experiment_id], max_results=1000, page_token=token)
        runs.extend(page)
        token = page.token
        if not token:
            return runs


def check_store(client: MlflowClient, experiment_name: str = EXPERIMENT_NAME) -> dict:
    """Return a report dictionary. 'problems' lists everything that is missing."""
    problems: list[str] = []
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return {"experiment": experiment_name, "problems": [f"experiment '{experiment_name}' not found"],
                "parents": [], "stage_counts": {}, "commit_values": {}}
    runs = fetch_all_runs(client, exp.experiment_id)
    children_of: dict[str, list] = defaultdict(list)
    parents = []
    for r in runs:
        pid = r.data.tags.get("mlflow.parentRunId")
        if pid:
            children_of[pid].append(r)
        else:
            parents.append(r)

    stage_counts = Counter(r.data.tags.get("stage", "<missing>") for r in runs)
    commit_values: dict[str, Counter] = defaultdict(Counter)
    for r in runs:
        commit_values[r.data.tags.get("stage", "<missing>")][r.data.tags.get("git_commit", "<missing>")] += 1

    # every run: required tags
    for r in runs:
        missing = [t for t in REQUIRED_TAGS if t not in r.data.tags]
        if missing:
            problems.append(f"run {r.info.run_id[:8]} ({r.info.run_name}): missing tags {missing}")

    parent_rows = []
    for p in parents:
        name = p.info.run_name
        kids = children_of.get(p.info.run_id, [])
        row = {"name": name, "run_id": p.info.run_id, "status": p.info.status,
               "children": len(kids), "problems": []}
        expected = EXPECTED_CHILDREN.get(name)
        if expected is not None and len(kids) != expected:
            row["problems"].append(f"expected {expected} children, found {len(kids)}")
        if name == "optuna_study":
            states = Counter(k.data.tags.get("optuna_state", "<missing>") for k in kids)
            row["states"] = dict(states)
            if dict(states) != EXPECTED_STATES:
                row["problems"].append(f"optuna_state counts {dict(states)} differ from {EXPECTED_STATES}")
            names = {k.info.run_name for k in kids}
            absent = [f"trial_{i}" for i in range(EXPECTED_CHILDREN['optuna_study']) if f"trial_{i}" not in names]
            if absent:
                row["problems"].append(f"missing trial runs: {absent[:5]}{'...' if len(absent) > 5 else ''}")
            for k in kids:
                miss_p = [x for x in REQUIRED_PARAMS if x not in k.data.params]
                miss_m = [x for x in TRIAL_METRICS if x not in k.data.metrics]
                if miss_p:
                    row["problems"].append(f"{k.info.run_name}: missing params {miss_p}")
                if miss_m:
                    row["problems"].append(f"{k.info.run_name}: missing metrics {miss_m}")
            files = list_artifact_names(client, p.info.run_id)
            row["artifacts"] = files
            for f in EXPECTED_PARENT_FILES:
                if not any(a.endswith(f) for a in files):
                    row["problems"].append(f"parent artifact missing: {f}")
            pngs = [a for a in files if a.lower().endswith(".png")]
            if len(pngs) < PARENT_PNG_COUNT:
                row["problems"].append(f"expected {PARENT_PNG_COUNT} PNG plots, found {len(pngs)}")
        if name == "ablation":
            for k in kids:
                miss_p = [x for x in ["lr", "batch_size", "hidden_dim", "n_layers", "dropout",
                                      "weight_decay", "epochs", "seed"] if x not in k.data.params]
                if miss_p:
                    row["problems"].append(f"{k.info.run_name}: missing params {miss_p}")
        parent_rows.append(row)
        problems.extend(f"{name} ({p.info.run_id[:8]}): {x}" for x in row["problems"])

    dirty = [(s, c) for s, cc in commit_values.items() for c in cc if "dirty" in c]
    return {"experiment": experiment_name, "n_runs": len(runs), "parents": parent_rows,
            "stage_counts": dict(stage_counts),
            "commit_values": {s: dict(c) for s, c in commit_values.items()},
            "dirty_commits": dirty, "problems": problems}


def to_markdown(rep: dict) -> str:
    lines = [f"# MLflow store check — experiment `{rep['experiment']}`", "",
             "Generated by `python -m src.mlflow_check` (read-only). Nothing was changed in the store.", ""]
    if "n_runs" in rep:
        lines += [f"- Total runs: {rep['n_runs']}", f"- Runs per stage tag: {rep['stage_counts']}", ""]
        lines += ["## Parent runs", "", "| name | run_id | status | children | problems |", "|---|---|---|---|---|"]
        for p in rep["parents"]:
            lines.append(f"| {p['name']} | {p['run_id']} | {p['status']} | {p['children']} | {len(p['problems'])} |")
        lines += ["", "## git_commit tag values per stage", ""]
        for s, c in rep["commit_values"].items():
            lines.append(f"- {s}: {c}")
        if rep["dirty_commits"]:
            lines.append(f"- WARNING: '+dirty' commits present: {rep['dirty_commits']}")
        for p in rep["parents"]:
            if "states" in p:
                lines += ["", f"## optuna_study details", f"- optuna_state counts: {p['states']}",
                          f"- parent artifacts: {p.get('artifacts')}"]
    lines += ["", "## Problems", ""]
    lines += [f"- {x}" for x in rep["problems"]] if rep["problems"] else ["- none found"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracking-uri", default=default_tracking_uri())
    ap.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "mlflow_check.md"))
    args = ap.parse_args()
    rep = check_store(MlflowClient(tracking_uri=args.tracking_uri))
    text = to_markdown(rep)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Report written to {args.out}")
    return 0 if not rep["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())