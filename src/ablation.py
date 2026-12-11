"""src/ablation.py - REQ-023: triage-only vs stay-only vs multi-task (5-fold CV on the POOL).

Run:  python -m src.ablation
Fixed default hyper-parameters (configs/default.yaml -> nn_default), NO tuning (that is M5).
The test set is NOT used (REQ-015).
"""
import json
import logging
import time

import mlflow
import pandas as pd
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient

from src.cv import run_cv
from src.data import ROOT, load_config
from src.preprocess import load_pool
from src.run_baselines import STAY_COLS, TRIAGE_COLS, fmt, md_table
from src.tracking import log_child_run, setup_mlflow, start_stage_run
from src.train import make_fit_predict, median_best_epoch

N_SPLITS = 5
NAN = float("nan")
VARIANTS = [("triage_only", True, False), ("stay_only", False, True),
            ("multitask_default", True, True)]


def variant_params(name, use_triage, use_stay, nn, seed, median_epoch):
    """Parameters logged to MLflow (master 11.3 names). Unused ones say so honestly."""
    if use_triage and use_stay:
        lam = nn["lambda_stay"]
    else:
        lam = 0.0 if use_triage else "n/a (stay loss only)"
    return {"variant": name, "use_triage": use_triage, "use_stay": use_stay,
            "lr": nn["lr"], "batch_size": nn["batch_size"], "hidden_dim": nn["hidden_dim"],
            "n_layers": nn["n_layers"], "dropout": nn["dropout"],
            "weight_decay": nn["weight_decay"], "lambda_stay": lam,
            "class_weight_power": nn["class_weight_power"] if use_triage else "n/a (no triage loss)",
            "epochs": median_epoch, "max_epochs": nn["max_epochs"], "patience": nn["patience"],
            "seed": seed, "n_splits": N_SPLITS}


def log_history(run_id, history):
    """Per-epoch train_loss / val_loss of fold 0 with step= (P4-8). Returns a status text."""
    try:
        now = int(time.time() * 1000)
        metrics = [Metric(key, float(v), now, step)
                   for key in ("train_loss", "val_loss")
                   for step, v in enumerate(history[key], start=1)]
        MlflowClient().log_batch(run_id, metrics=metrics)
        return f"ok ({len(history['val_loss'])} epochs)"
    except Exception as exc:                       # say it honestly, do not hide
        return f"FAILED: {exc}"


def baseline_rows():
    """M3 baseline CV rows (docs/results_baselines_cv.csv) for side-by-side tables."""
    path = ROOT / "docs" / "results_baselines_cv.csv"
    if not path.exists():
        return {}
    return {r["model"]: r for r in pd.read_csv(path).to_dict("records")}


def triage_table(records, base):
    header = ["model"] + TRIAGE_COLS + ["critical_missed_as_normal (total, pool)", "run"]
    rows = []
    for name in ("majority", "logreg", "rf"):
        r = base.get(name)
        if r:
            rows.append([f"{name} (baseline)"] + [fmt(r, c) for c in TRIAGE_COLS]
                        + [f"{r['critical_missed_total']:.0f}", str(r["run_id"])[:8]])
    for r in records:
        missed = "n/a" if r["critical_missed_total"] is None else f"{r['critical_missed_total']:.0f}"
        rows.append([f"NN {r['variant']}"] + [fmt(r, c) for c in TRIAGE_COLS] + [missed, r["run_id"][:8]])
    return header, rows


def stay_table(records, base):
    med = base.get("median_stay", {}).get("cv_stay_mae_min")

    def gain(mae):
        if med is None or mae != mae or med != med:
            return "n/a"
        return f"{100.0 * (med - mae) / med:+.1f} %"

    header = ["model", "stay_mae_min", "stay_rmse_min", "stay_r2_log", "MAE vs median", "run"]
    rows = []
    for name in ("median_stay", "ridge", "gb_reg"):
        r = base.get(name)
        if r:
            rows.append([f"{name} (baseline)", fmt(r, "stay_mae_min", 1), fmt(r, "stay_rmse_min", 1),
                         fmt(r, "stay_r2_log"), gain(r["cv_stay_mae_min"]), str(r["run_id"])[:8]])
    for r in records:
        rows.append([f"NN {r['variant']}", fmt(r, "stay_mae_min", 1), fmt(r, "stay_rmse_min", 1),
                     fmt(r, "stay_r2_log"), gain(r.get("cv_stay_mae_min", NAN)), r["run_id"][:8]])
    return header, rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    seed, sat, nn = cfg["seed"], cfg["cleaning"]["saturation_min_valid"], cfg["nn_default"]

    pool = load_pool(cfg)
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        assert len(pool) == len(json.load(f)["pool_idx"]), "pool size differs from saved split"
    print("pool rows:", len(pool), "| test set NOT used")
    print("MLflow store:", setup_mlflow())

    records, history_status = [], "not attempted"
    with start_stage_run("ablation", seed) as parent:
        mlflow.log_param("n_pool_rows", len(pool))
        mlflow.log_param("n_splits", N_SPLITS)
        for name, use_triage, use_stay in VARIANTS:
            fold_records = []
            res = run_cv(pool, make_fit_predict(nn, seed, use_triage, use_stay, fold_records),
                         seed, N_SPLITS, sat)
            summary = dict(res.summary)
            best_epochs = [r["best_epoch"] for r in fold_records]
            median_epoch = median_best_epoch(fold_records)
            total_missed = None
            if use_triage:    # sum over folds = whole pool (same rule as P3-11)
                total_missed = sum(m["critical_missed_as_normal"] for m in res.fold_metrics)
                summary["cv_critical_missed_as_normal_total"] = total_missed
            summary["best_epoch_median"] = median_epoch
            for k, e in enumerate(best_epochs):
                summary[f"best_epoch_fold{k}"] = e
            params = variant_params(name, use_triage, use_stay, nn, seed, median_epoch)
            run_id = log_child_run(name, "ablation", seed, params, summary)
            if name == "multitask_default":
                history_status = log_history(run_id, fold_records[0]["history"])
            records.append({"variant": name, "run_id": run_id, "critical_missed_total": total_missed,
                            "best_epochs": str(best_epochs), **summary})
        parent_id = parent.info.run_id

    base = baseline_rows()
    th, trows = triage_table(records, base)
    sh, srows = stay_table(records, base)
    md = ("# Ablation + baselines, 5-fold CV on the pool (1013 rows), seed 42\n\n"
          f"MLflow parent run: `{parent_id}` (experiment triagenet, stage ablation). "
          "Mean \u00b1 std over 5 folds. Fixed default hyper-parameters, NOT tuned. "
          "Test set NOT used. 'n/a' = metric does not apply to that variant.\n\n"
          "## Triage\n\n" + md_table(th, trows) +
          "\n\n## Stay (ED length of stay, minutes)\n\n" + md_table(sh, srows) +
          "\n\n## Best epoch per fold (early stopping)\n\n" +
          md_table(["variant", "best epochs (fold 0..4)", "median"],
                   [[r["variant"], r["best_epochs"], str(r["best_epoch_median"])] for r in records]) + "\n")
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "results_ablation_cv.md").write_text(md, encoding="utf-8")
    pd.DataFrame(records).to_csv(out / "results_ablation_cv.csv", index=False)

    print("\nPARENT RUN ID:", parent_id)
    print("per-epoch history of multitask_default fold 0:", history_status)
    print("\nTRIAGE\n" + pd.DataFrame(trows, columns=th).to_string(index=False))
    print("\nSTAY\n" + pd.DataFrame(srows, columns=sh).to_string(index=False))
    print("\nbest epochs per fold:")
    for r in records:
        print(f"  {r['variant']:<18} {r['best_epochs']}  median {r['best_epoch_median']}")
    print("\nfull run ids:")
    for r in records:
        print(f"  {r['variant']:<18} {r['run_id']}")


if __name__ == "__main__":
    main()