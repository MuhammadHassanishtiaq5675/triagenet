"""M6 (REQ-035): per-epoch train_loss / val_loss curves for the BEST Optuna trial.

What it does (simple words):
  1. Reads the best hyper-parameters from artifacts/tuning/best_params.json.
  2. Finds the matching trial run (trial_<n>) in the MLflow store and checks the params are identical.
  3. Re-runs the SAME 5-fold CV (seed 42, pool only, test set NOT used) with that config.
  4. Compares the new mean scores with the stored scores of the trial = reproducibility evidence.
  5. Logs fold-0 loss curves (step = epoch) in ONE new nested run under a NEW parent run
     'best_trial_history' (stage tag best_trial_history). Existing runs are never changed.

Run:  python -m src.best_trial_history --no-log   (check only, writes nothing to MLflow)
      python -m src.best_trial_history             (check + log + docs/ files)
Back up mlflow.db first (P6-1).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from mlflow.tracking import MlflowClient

TUNED = ["lr", "weight_decay", "hidden_dim", "n_layers", "dropout", "batch_size",
         "lambda_stay", "class_weight_power"]
TRIAL_KEYS = ("trial_number", "trial", "best_trial", "trial_no")
COMPARE = ["cv_macro_f1", "cv_critical_recall", "cv_stay_mae_min"]
TOL = 1e-6


def read_best_params(path: Path) -> tuple[dict, int | None, dict]:
    """Return (the 8 tuned params, trial number or None, whole json). Accepts flat or nested json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    box = next((data[k] for k in ("params", "best_params") if isinstance(data.get(k), dict)), data)
    missing = [k for k in TUNED if k not in box]
    if missing:
        raise KeyError(f"best_params.json is missing {missing}; keys found: {sorted(box)}")
    trial = next((int(data[k]) for k in TRIAL_KEYS if isinstance(data.get(k), (int, float))), None)
    return {k: box[k] for k in TUNED}, trial, data


def build_nn_cfg(base: dict, params: dict) -> dict:
    """nn_default values + the tuned values (max_epochs, patience, huber_delta stay fixed, P5-12)."""
    cfg = dict(base)
    cfg.update(params)
    return cfg


def find_trial_run(client: MlflowClient, experiment_name: str, trial_number: int):
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"experiment '{experiment_name}' not found")
    runs = client.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = 'trial_{trial_number}'")
    runs = [r for r in runs if r.data.tags.get("stage") == "tuning"]
    if len(runs) != 1:
        raise ValueError(f"expected exactly 1 run trial_{trial_number}, found {len(runs)}")
    return runs[0]


def params_match(run_params: dict, params: dict, rel: float = 1e-6) -> list[str]:
    """Names of params whose values differ between the MLflow run and best_params.json."""
    bad = []
    for k, v in params.items():
        got = run_params.get(k)
        try:
            same = got is not None and math.isclose(float(got), float(v), rel_tol=rel, abs_tol=1e-12)
        except ValueError:
            same = False
        if not same:
            bad.append(f"{k}: run={got} json={v}")
    return bad


def compare_scores(stored: dict, repro: dict, tol: float = TOL) -> list[dict]:
    rows = []
    for k in COMPARE:
        s, r = stored.get(k), repro.get(k)
        diff = None if s is None or r is None else r - s
        rows.append({"metric": k, "stored": s, "reproduced": r, "diff": diff,
                     "match": diff is not None and abs(diff) <= tol})
    return rows


def plot_history(history: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep, history["train_loss"], label="train_loss")
    ax.plot(ep, history["val_loss"], label="val_loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial", type=int, default=None, help="trial number if best_params.json has none")
    ap.add_argument("--no-log", action="store_true", help="only check reproducibility, write nothing")
    args = ap.parse_args()

    # heavy imports only here (keeps the helper functions above easy to test)
    import mlflow
    from src import ablation  # reuses the exact same loading code as the ablation run
    from src.cv import run_cv
    from src.tracking import log_child_run, setup_mlflow, start_stage_run
    from src.train import make_fit_predict, median_best_epoch

    cfg = ablation.load_config()
    seed, sat, nn = cfg["seed"], cfg["cleaning"]["saturation_min_valid"], cfg["nn_default"]
    root = ablation.ROOT
    params, trial_json, raw = read_best_params(root / "artifacts" / "tuning" / "best_params.json")
    trial = args.trial if args.trial is not None else trial_json
    if trial is None:
        raise SystemExit("trial number not in best_params.json: run again with --trial 5")
    print(f"best params read; trial number = {trial}")
    print("MLflow store:", setup_mlflow())
    client = MlflowClient()
    src_run = find_trial_run(client, "triagenet", trial)
    bad = params_match(src_run.data.params, params)
    if bad:
        raise SystemExit(f"STOP: params differ between MLflow run and best_params.json: {bad}")
    print(f"params identical to MLflow run trial_{trial} ({src_run.info.run_id})")

    pool = ablation.load_pool(cfg)
    print("pool rows:", len(pool), "| test set NOT used")
    records: list = []
    res = run_cv(pool, make_fit_predict(build_nn_cfg(nn, params), seed, True, True, records),
                 seed, ablation.N_SPLITS, sat)
    summary = dict(res.summary)
    if "cv_macro_f1" not in summary:
        raise SystemExit(f"unexpected summary keys: {sorted(summary)}")
    median_epoch = median_best_epoch(records)
    summary["best_epoch_median"] = median_epoch
    stored = dict(src_run.data.metrics)
    rows = compare_scores(stored, summary)
    rows.append({"metric": "best_epoch_median", "stored": stored.get("best_epoch_median"),
                 "reproduced": float(median_epoch), "diff": None, "match": None})
    rows[-1]["diff"] = None if rows[-1]["stored"] is None else rows[-1]["reproduced"] - rows[-1]["stored"]
    rows[-1]["match"] = rows[-1]["diff"] == 0
    for r in rows:
        print(f"{r['metric']:<20} stored={r['stored']}  reproduced={r['reproduced']}  diff={r['diff']}  match={r['match']}")
    all_match = all(r["match"] for r in rows)
    print("REPRODUCED (all within 1e-6):", all_match)
    fold0 = next(r for r in records if r["fold"] == 0)
    print("fold-0 epochs recorded:", len(fold0["history"]["val_loss"]), "| best epoch:", fold0["best_epoch"])
    if args.no_log:
        print("--no-log: nothing written")
        return 0

    log_params = {**{k: params[k] for k in TUNED}, "epochs": median_epoch, "seed": seed}
    with start_stage_run("best_trial_history", seed) as parent:
        run_id = log_child_run("best_trial_history", "best_trial_history", seed, log_params,
                               {**summary, **{f"stored_{r['metric']}": r["stored"] for r in rows
                                              if r["stored"] is not None}})
        status = ablation.log_history(run_id, fold0["history"])
        for k, v in {"source_trial": str(trial), "source_trial_run_id": src_run.info.run_id,
                     "reproduced_all_within_1e-6": str(all_match), "fold": "0"}.items():
            client.set_tag(run_id, k, v)
        parent_id = parent.info.run_id
    out = root / "docs"
    out.mkdir(exist_ok=True)
    png = out / "best_trial_loss_curves.png"
    plot_history(fold0["history"], png, f"Optuna trial {trial}, fold 0 (best epoch {fold0['best_epoch']})")
    lines = [f"# Best trial {trial}: reproducibility check and fold-0 loss curves\n",
             f"- Source trial run: `{src_run.info.run_id}`", f"- New parent run: `{parent_id}`",
             f"- New child run (curves): `{run_id}` ({status})", "- Pool only, 5-fold CV, seed 42, test set NOT used\n",
             "| metric | stored (Optuna trial) | reproduced now | diff | match |", "|---|---|---|---|---|"]
    lines += [f"| {r['metric']} | {r['stored']} | {r['reproduced']} | {r['diff']} | {r['match']} |" for r in rows]
    lines += ["", "![curves](best_trial_loss_curves.png)", ""]
    (out / "results_best_trial_history.md").write_text("\n".join(lines), encoding="utf-8")
    print("PARENT RUN ID:", parent_id, "| CHILD RUN ID:", run_id, "| history:", status)
    print("written: docs/results_best_trial_history.md, docs/best_trial_loss_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())