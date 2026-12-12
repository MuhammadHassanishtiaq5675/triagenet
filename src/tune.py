"""src/tune.py - M5: Optuna study (50 trials x 5-fold CV) with nested MLflow runs.

Run:   python -m src.tune --dry-run --trials 3     (timing test, writes only to a temp folder)
       python -m src.tune --trials 50              (the real study; safe to stop and run again = resume)
       python -m src.tune --report-only            (rebuild plots/tables from the finished study)

Only the POOL is used. The test set is never touched (REQ-015).
"""
import argparse
import json
import logging
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlflow
import numpy as np
import optuna
from mlflow.tracking import MlflowClient

from src import tuning_report
from src.cv import run_cv
from src.data import ROOT, load_config
from src.evaluate import summarize
from src.preprocess import load_pool
from src.search_space import PARAM_NAMES, build_cfg, default_trial_params, suggest_params
from src.study_utils import (STUDY_NAME, count_finished, count_states, make_study, select_best,
                             storage_url)
from src.tracking import EXPERIMENT, log_child_run, setup_mlflow, start_stage_run
from src.train import make_fit_predict, median_best_epoch

logger = logging.getLogger(__name__)


@dataclass
class Paths:
    """Where the study writes. Real run = project files; dry run / tests = temp folder."""
    optuna_db: Path
    mlflow_db: Optional[Path]
    mlflow_artifacts: Optional[Path]
    best_params: Path
    docs: Path


def real_paths():
    return Paths(ROOT / "optuna.db", None, None,
                 ROOT / "artifacts" / "tuning" / "best_params.json", ROOT / "docs")


def temp_paths():
    base = Path(tempfile.mkdtemp(prefix="triagenet_dryrun_"))
    return Paths(base / "optuna.db", base / "mlflow.db", base / "mlartifacts",
                 base / "best_params.json", base / "docs")


def make_objective(pool, nn_default, seed, sat, n_splits):
    """One trial = 5-fold CV of the multi-task net with the suggested hyper-parameters."""
    def objective(trial):
        params = suggest_params(trial)
        cfg = build_cfg(nn_default, params)
        records, done, macro = [], [], []

        def after_fold(k, metrics):
            done.append(metrics)
            macro.append(float(metrics["macro_f1"]))
            trial.report(float(np.mean(macro)), step=k)       # running mean after each fold
            if trial.should_prune():
                raise optuna.TrialPruned()

        pruned = False
        try:
            res = run_cv(pool, make_fit_predict(cfg, seed, True, True, records),
                         seed, n_splits, sat, after_fold=after_fold)
            summary = dict(res.summary)
        except optuna.TrialPruned:
            pruned = True
            summary = dict(summarize(done, "cv_"))             # partial result is still logged
            summary["n_folds_done"] = len(done)

        epochs = median_best_epoch(records)
        if not pruned:
            summary["cv_critical_missed_as_normal_total"] = sum(
                m["critical_missed_as_normal"] for m in done)
        summary["best_epoch_median"] = epochs
        for k, r in enumerate(records):
            summary[f"best_epoch_fold{k}"] = r["best_epoch"]

        log_params = {"trial_number": trial.number, **{n: params[n] for n in PARAM_NAMES},
                      "epochs": epochs, "max_epochs": cfg["max_epochs"], "patience": cfg["patience"],
                      "huber_delta": cfg.get("huber_delta", 1.0), "seed": seed, "n_splits": n_splits}
        run_id = log_child_run(f"trial_{trial.number}", "tuning", seed, log_params, summary)
        client = MlflowClient()
        client.set_tag(run_id, "optuna_state", "PRUNED" if pruned else "COMPLETE")
        client.set_tag(run_id, "trial_number", str(trial.number))

        trial.set_user_attr("mlflow_run_id", run_id)
        trial.set_user_attr("epochs", epochs)
        trial.set_user_attr("summary", {k: float(v) for k, v in summary.items()
                                        if v is not None and math.isfinite(float(v))})
        if pruned:
            raise optuna.TrialPruned()
        score = float(summary["cv_macro_f1"])
        if not math.isfinite(score):
            raise ValueError("cv_macro_f1 is not a finite number")
        return score
    return objective


def progress(study, trial):
    secs = trial.duration.total_seconds() if trial.duration is not None else float("nan")
    val = "pruned" if trial.value is None else f"{trial.value:.4f}"
    try:
        best = f"{study.best_value:.4f}"
    except ValueError:
        best = "-"
    print(f"trial {trial.number:>3} | {trial.state.name:<8} | cv_macro_f1 {val:>7} | "
          f"{secs:6.1f} s | best so far {best}", flush=True)


def run_study(pool, nn_default, seed, sat, n_trials, n_splits, paths, study_name=STUDY_NAME,
              experiment=EXPERIMENT, pruner=None, report_only=False):
    """Run (or resume) the study until it has n_trials finished trials, then write the reports."""
    print("MLflow store:", setup_mlflow(experiment=experiment, db_path=paths.mlflow_db,
                                        artifact_dir=paths.mlflow_artifacts))
    study = make_study(study_name, storage_url(paths.optuna_db), seed, pruner)
    if not report_only and len(study.trials) == 0:
        study.enqueue_trial(default_trial_params(nn_default))   # trial 0 = default config (P5-1)
    finished = count_finished(study)
    remaining = 0 if report_only else max(0, n_trials - finished)
    print(f"study {study_name}: {finished} trials already finished, {remaining} to run")

    runtime = None
    with start_stage_run("optuna_report" if report_only else "optuna_study", seed) as parent:
        parent_id = parent.info.run_id
        mlflow.log_params({"study_name": study_name, "n_trials_target": n_trials,
                           "finished_before": finished, "n_splits": n_splits, "seed": seed,
                           "sampler": "TPESampler", "pruner": type(study.pruner).__name__})
        if remaining:
            t0 = time.perf_counter()
            study.optimize(make_objective(pool, nn_default, seed, sat, n_splits),
                           n_trials=remaining, callbacks=[progress])
            runtime = time.perf_counter() - t0
            mlflow.log_metric("runtime_seconds", runtime)
        counts = count_states(study)
        mlflow.log_metrics({"n_complete": counts["COMPLETE"], "n_pruned": counts["PRUNED"],
                            "n_fail": counts["FAIL"]})

        best, info, files = None, {}, []
        try:
            best = select_best(study)
        except ValueError:
            print("no COMPLETE trial yet: no best_params.json written")
        if best is not None:
            files, info = tuning_report.write_all(study, best, study_name, seed, parent_id,
                                                  runtime, paths.best_params, paths.docs)
            for f in files:
                mlflow.log_artifact(str(f), artifact_path="tuning")
            mlflow.log_metric("best_cv_macro_f1", float(best.value))
            mlflow.log_param("best_trial_number", best.number)
            default = study.trials[0]
            if default.value is not None:
                mlflow.log_metric("default_cv_macro_f1", float(default.value))

    return {"study": study, "best": best, "parent_run_id": parent_id, "counts": count_states(study),
            "runtime": runtime, "files": files, "info": info,
            "trial_seconds": [t.duration.total_seconds() for t in study.trials
                              if t.duration is not None]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="M5 Optuna tuning (pool only, test set not used)")
    ap.add_argument("--trials", type=int, default=50, help="total finished trials wanted in the study")
    ap.add_argument("--dry-run", action="store_true", help="temp folder only, real files untouched")
    ap.add_argument("--report-only", action="store_true", help="rebuild plots/tables, run no trials")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("src.cv").setLevel(logging.WARNING)       # one line per trial is enough
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    cfg = load_config()
    seed, sat = cfg["seed"], cfg["cleaning"]["saturation_min_valid"]
    nn = dict(cfg["nn_default"])
    for key, value in (("patience", 20), ("huber_delta", 1.0)):
        if key not in nn:
            logger.warning("nn_default has no %s, using %s", key, value)
            nn[key] = value

    pool = load_pool(cfg)
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        assert len(pool) == len(json.load(f)["pool_idx"]), "pool size differs from saved split"
    print("pool rows:", len(pool), "| test set NOT used")

    paths = temp_paths() if args.dry_run else real_paths()
    if args.dry_run:
        print("DRY RUN: everything is written to", paths.optuna_db.parent)
    res = run_study(pool, nn, seed, sat, args.trials, 5, paths, report_only=args.report_only)

    print("\nPARENT RUN ID:", res["parent_run_id"])
    print("trial states:", res["counts"])
    if res["trial_seconds"]:
        avg = sum(res["trial_seconds"]) / len(res["trial_seconds"])
        print(f"average {avg:.1f} s per trial -> about {avg * 50 / 60:.0f} min for 50 trials "
              "(estimate only; pruned trials are shorter)")
    if res["best"] is not None:
        b = res["best"]
        print(f"best trial {b.number}: cv_macro_f1 {b.value:.4f}, epochs {b.user_attrs['epochs']}")
        print("best params:", json.dumps({n: b.params[n] for n in PARAM_NAMES}))
        diff = res["info"].get("default_vs_ablation_diff")
        if diff is not None:
            print(f"trial 0 minus M4 ablation multitask_default macro-F1: {diff:+.6f}")
    print("files written:")
    for f in res["files"]:
        print("  ", f)


if __name__ == "__main__":
    main()