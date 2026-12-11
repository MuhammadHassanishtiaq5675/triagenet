"""src/run_baselines.py - run the 6 baselines with 5-fold CV on the POOL and log to MLflow.

Run:  python -m src.run_baselines
The test set is NOT used here (REQ-015); test_ numbers of baselines come in M7.
"""
import json
import logging
import sys

import mlflow
import pandas as pd

from src.baselines import (MODEL_PARAMS, STAY_NAMES, TRIAGE_NAMES, stay_fit_predict,
                           triage_fit_predict)
from src.cv import run_cv
from src.data import ROOT, load_config
from src.preprocess import load_pool
from src.tracking import log_child_run, setup_mlflow, start_stage_run

N_SPLITS = 5
TRIAGE_COLS = ["macro_f1", "balanced_accuracy", "triage_accuracy", "critical_recall",
               "critical_precision"]
STAY_COLS = ["stay_mae_min", "stay_rmse_min", "stay_r2_log"]


def fmt(rec, metric, digits=3):
    mean, std = rec.get(f"cv_{metric}", float("nan")), rec.get(f"cv_{metric}_std", float("nan"))
    return "n/a" if mean != mean else f"{mean:.{digits}f} ± {std:.{digits}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    seed, sat = cfg["seed"], cfg["cleaning"]["saturation_min_valid"]

    pool = load_pool(cfg)
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        assert len(pool) == len(json.load(f)["pool_idx"]), "pool size differs from saved split"
    print("pool rows:", len(pool), "| test set NOT used")

    print("MLflow store:", setup_mlflow())
    records = []
    with start_stage_run("baselines", seed) as parent:
        mlflow.log_param("n_pool_rows", len(pool))
        mlflow.log_param("n_splits", N_SPLITS)
        for task, names, make_fp in [("triage", TRIAGE_NAMES, triage_fit_predict),
                                     ("stay", STAY_NAMES, stay_fit_predict)]:
            for name in names:
                res = run_cv(pool, make_fp(name, seed), seed, N_SPLITS, sat)
                summary = dict(res.summary)
                total_missed = None
                if task == "triage":   # P3-11: sum over folds = whole pool, each row validated once
                    total_missed = sum(m["critical_missed_as_normal"] for m in res.fold_metrics)
                    summary["cv_critical_missed_as_normal_total"] = total_missed
                params = {"task": task, "model": name, "seed": seed, "n_splits": N_SPLITS,
                          **MODEL_PARAMS[name]}
                run_id = log_child_run(name, "baselines", seed, params, summary)
                records.append({"task": task, "model": name, "run_id": run_id,
                                "critical_missed_total": total_missed, **summary})
        parent_id = parent.info.run_id

    # ---- tables (real numbers only, straight from the CV above) ----
    med = next(r for r in records if r["model"] == "median_stay")["cv_stay_mae_min"]
    trows, srows = [], []
    for r in records:
        if r["task"] == "triage":
            trows.append([r["model"]] + [fmt(r, c) for c in TRIAGE_COLS]
                         + [f"{r['critical_missed_total']:.0f}", r["run_id"][:8]])
        else:
            gain = 100.0 * (med - r["cv_stay_mae_min"]) / med
            srows.append([r["model"], fmt(r, "stay_mae_min", 1), fmt(r, "stay_rmse_min", 1),
                          fmt(r, "stay_r2_log"), f"{gain:+.1f} %", r["run_id"][:8]])
    th = ["model"] + TRIAGE_COLS + ["critical_missed_as_normal (total, pool)", "run"]
    sh = ["model", "stay_mae_min", "stay_rmse_min", "stay_r2_log", "MAE vs median", "run"]

    md = ("# Baselines, 5-fold CV on the pool (1013 rows), seed 42\n\n"
          f"MLflow parent run: `{parent_id}` (experiment triagenet). Mean ± std over 5 folds. "
          "Test set NOT used.\n\n## Triage\n\n" + md_table(th, trows) +
          "\n\n## Stay (ED length of stay, minutes)\n\n" + md_table(sh, srows) + "\n")
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "results_baselines_cv.md").write_text(md, encoding="utf-8")
    pd.DataFrame(records).to_csv(out / "results_baselines_cv.csv", index=False)

    print("\nPARENT RUN ID:", parent_id)
    print("\nTRIAGE\n" + pd.DataFrame(trows, columns=th).to_string(index=False))
    print("\nSTAY\n" + pd.DataFrame(srows, columns=sh).to_string(index=False))
    print("\nfull run ids:")
    for r in records:
        print(f"  {r['model']:<12} {r['run_id']}")


if __name__ == "__main__":
    sys.exit(main())