"""M7 - final training, the ONE test evaluation, and the export of the final model.

Three modes (proposal P7-3):

    python -m src.final_train --dry-run
        Runs the WHOLE pipeline in a temporary folder and a temporary MLflow
        store, but evaluates on the POOL (in-sample). The test rows are never
        read. Use it to prove that every step works before the real run.

    python -m src.final_train --repro-check
        Trains the model of record twice (pool only) and compares the weights
        and predictions. The test rows are never read.

    python -m src.final_train --final --yes-use-test-set
        The ONLY mode that reads the test rows. It refuses to run if
        artifacts/test_eval_lock.json exists (the test set was already used).

What is evaluated (all pre-specified, nothing is chosen afterwards - P7-4/P7-5):
    * the tuned multi-task network (trial 5 of best_params.json)  = model of record
    * 3 ablation variants (default config, their own median best epochs)
    * 6 baselines (fixed defaults of M3)
All models are refitted on the whole pool; none is tuned on the test set.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch  # noqa: F401  (needed for load_model)
import numpy as np
import torch
from mlflow.tracking import MlflowClient

from src.ablation import VARIANTS, variant_params
from src.baselines import (MODEL_PARAMS, STAY_NAMES, TRIAGE_NAMES, stay_fit_predict,
                           triage_fit_predict)
from src.cv import FoldData
from src.data import (ROOT, add_targets, clean_structural, file_sha256, load_config,
                      load_raw)
from src.evaluate import stay_metrics, triage_metrics, with_prefix
from src.export_artifacts import (ARTIFACT_NAMES, LoggedModel, copy_to_repo, finite_only,
                                  preprocessor_type, roundtrip_check, save_model_files,
                                  upload_to_mlflow, write_json)
from src.final_fit import (build_final_cfg, fit_fixed, prepare_pool, states_equal)
from src.final_report import (bootstrap_ci_macro_f1, classification_text, confusion,
                              error_table, plot_confusion, plot_stay, stay_vs_median,
                              write_error_analysis, write_results)
from src.mlflow_check import default_tracking_uri
from src.preprocess import STAY_COL, build_schema, load_pool, transform
from src.tracking import git_commit, log_child_run, run_tags, setup_mlflow
from src.train import predict

logger = logging.getLogger(__name__)

LOCK_PATH = ROOT / "artifacts" / "test_eval_lock.json"
BEST_PARAMS_PATH = ROOT / "artifacts" / "tuning" / "best_params.json"
DISCLAIMER = ("Educational prototype - not for real clinical use. Trained on a small "
              "public dataset from two Korean emergency departments (KTAS), "
              "simplified to 3 levels.")

# Child runs of the M4 ablation (see PROJECT_PROGRESS section 9). Their logged
# `epochs` parameter = median best epoch of the 5 folds (P4-5).
ABLATION_RUN_IDS = {"triage_only": "a1a05a55f9e54ac0840ad75f95c5a383",
                    "stay_only": "73053772ad034819b2e0cd1eaa1132b3",
                    "multitask_default": "acd86b7c6d09479e9d82bfdf41419f3e"}
EXPECTED_ABLATION_EPOCHS = {"triage_only": 22, "stay_only": 11, "multitask_default": 24}

CV_FILES = {"baselines": ROOT / "docs" / "results_baselines_cv.csv",
            "ablation": ROOT / "docs" / "results_ablation_cv.csv",
            "tuning: default vs tuned": ROOT / "docs" / "results_tuning_cv.csv"}


class LockError(RuntimeError):
    """The test set was already used (lock file exists) or a guard failed."""


# ----------------------------------------------------------------- inputs
def read_best_params(path: Path = BEST_PARAMS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_ablation_epochs(tracking_uri: str | None = None) -> dict:
    """Median best epochs of the ablation variants, READ-ONLY from the real store."""
    client = MlflowClient(tracking_uri=tracking_uri or default_tracking_uri())
    found = {}
    for name, run_id in ABLATION_RUN_IDS.items():
        params = client.get_run(run_id).data.params
        if "epochs" not in params:
            raise RuntimeError(f"ablation run {name} has no logged 'epochs' parameter")
        found[name] = int(float(params["epochs"]))
    if found != EXPECTED_ABLATION_EPOCHS:
        raise RuntimeError(f"ablation epochs {found} differ from the recorded "
                           f"{EXPECTED_ABLATION_EPOCHS}; stop and check")
    return found


# ------------------------------------------------------------ test guards
def read_lock(path: Path = LOCK_PATH):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def check_lock(path: Path = LOCK_PATH, override_reason: str | None = None):
    """Refuse a second test evaluation unless an override reason is given."""
    path = Path(path)
    if not path.exists():
        return None
    if not override_reason:
        raise LockError(f"{path} exists: the test set was already used. Nothing was run. "
                        "A second evaluation needs --override-lock 'reason' and a DECISIONS entry.")
    shutil.copy2(path, path.with_name("test_eval_lock.previous.json"))
    return override_reason


def write_lock(path: Path, status: str, run_id: str | None = None,
               override_reason: str | None = None) -> dict:
    data = {"status": status, "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(), "mlflow_run_id": run_id,
            "override_reason": override_reason}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def ensure_git_ready():
    """Tracked files must be committed, and this script itself must be in git."""
    dirty = _git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        raise LockError("uncommitted changes in tracked files - commit first:\n" + dirty)
    if _git("ls-files", "--error-unmatch", "src/final_train.py").returncode != 0:
        raise LockError("src/final_train.py is not committed yet - commit and push it first")


def backup_stores() -> Path:
    """Copy mlflow.db, optuna.db and mlartifacts/ OUTSIDE the repo (P6-1)."""
    dest = ROOT.parent / "backups" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("mlflow.db", "optuna.db"):
        shutil.copy2(ROOT / name, dest / name)
    if (ROOT / "mlartifacts").exists():
        shutil.copytree(ROOT / "mlartifacts", dest / "mlartifacts")
    return dest


def load_test_rows(config: dict):
    """The ONLY function that reads the test rows. Called only by --final.

    It rebuilds the cleaned table exactly like src/data.py and checks that the
    saved split matches: raw-file checksum, row counts, pool rows == load_pool(),
    no overlap, test class counts == the recorded ones.
    """
    split = json.loads((ROOT / config["paths"]["split_indices"]).read_text(encoding="utf-8"))
    csv_path = ROOT / config["paths"]["raw_csv"]
    if file_sha256(csv_path) != split["csv_sha256"]:
        raise LockError("raw CSV checksum differs from the one stored with the split")
    frame = add_targets(clean_structural(load_raw(csv_path, config["paths"]["csv_sep"]), config), config)
    if len(frame) != split["n_rows"]:
        raise LockError(f"cleaned table has {len(frame)} rows, split expects {split['n_rows']}")
    if set(split["pool_idx"]) & set(split["test_idx"]):
        raise LockError("pool and test indices overlap")
    pool_part = frame.iloc[split["pool_idx"]]
    pool_real = load_pool(config)
    try:
        np.testing.assert_array_equal(pool_part["triage_level"].to_numpy(),
                                      pool_real["triage_level"].to_numpy())
        np.testing.assert_array_equal(pool_part[STAY_COL].to_numpy(dtype=float),
                                      pool_real[STAY_COL].to_numpy(dtype=float))
    except AssertionError as exc:
        raise LockError("pool rows rebuilt from the split differ from load_pool()") from exc
    test_df = frame.iloc[split["test_idx"]].reset_index(drop=True)
    counts = {int(k): int(v) for k, v in split["test_class_counts"].items()}
    got = {int(k): int(v) for k, v in test_df["triage_level"].value_counts().items()}
    if counts != got:
        raise LockError(f"test class counts {got} differ from recorded {counts}")
    return test_df


# ------------------------------------------------------------- evaluation
def _main_params(train_cfg: dict, epochs: int, seed: int) -> dict:
    """The 10 parameter names of master 11.3."""
    return {"lr": float(train_cfg["lr"]), "batch_size": int(train_cfg["batch_size"]),
            "hidden_dim": int(train_cfg["hidden_dim"]), "n_layers": int(train_cfg["n_layers"]),
            "dropout": float(train_cfg["dropout"]),
            "weight_decay": float(train_cfg["weight_decay"]),
            "lambda_stay": float(train_cfg["lambda_stay"]),
            "class_weight_power": float(train_cfg["class_weight_power"]),
            "epochs": int(epochs), "seed": int(seed)}


def _triage_part(y_true, pred, prefix):
    return with_prefix(triage_metrics(y_true, np.asarray(pred)), prefix)


def _stay_part(minutes, z_pred, stay_tf, prefix):
    return with_prefix(stay_metrics(minutes, np.asarray(z_pred), stay_tf), prefix)


def evaluate_models(pool, eval_df, best: dict, nn_default: dict, ablation_epochs: dict,
                    seed: int, sat: int, prefix: str) -> dict:
    """Fit everything on `pool`, score everything on `eval_df` (test rows only in --final)."""
    data = prepare_pool(pool, sat)                       # fitted on the pool only
    X_eval = transform(data.pre, eval_df)
    y_eval = eval_df["triage_level"].to_numpy().astype(np.int64)
    minutes_eval = eval_df[STAY_COL].to_numpy(dtype=float)
    z_eval = np.asarray(data.stay_tf.transform(minutes_eval), dtype=float)
    train_cfg, epochs = build_final_cfg(best, nn_default)

    # 1) model of record: tuned multi-task network, fixed epochs, whole pool
    fit = fit_fixed(data.X, data.y, data.z, train_cfg, epochs, seed)
    probs, z_pred = predict(fit.model, X_eval)
    probs, z_pred = np.asarray(probs), np.asarray(z_pred)
    pred = probs.argmax(axis=1)
    records = [{"name": "multitask_tuned", "kind": "model of record", "child": False,
                "params": _main_params(train_cfg, epochs, seed),
                "metrics": {**_triage_part(y_eval, pred, prefix),
                            **_stay_part(minutes_eval, z_pred, data.stay_tf, prefix)}}]

    # 2) ablation variants at the default config, each with its own median epoch
    for name, use_triage, use_stay in VARIANTS:
        ep = ablation_epochs[name]
        f = fit_fixed(data.X, data.y, data.z, dict(nn_default), ep, seed, use_triage, use_stay)
        p, zz = predict(f.model, X_eval)
        metrics = {}
        if use_triage:
            metrics.update(_triage_part(y_eval, np.asarray(p).argmax(axis=1), prefix))
        if use_stay:
            metrics.update(_stay_part(minutes_eval, zz, data.stay_tf, prefix))
        records.append({"name": name, "kind": "ablation (default config)", "child": True,
                        "params": variant_params(name, use_triage, use_stay, nn_default, seed, ep),
                        "metrics": metrics})

    # 3) baselines: same fit_predict functions as in CV, fold = (whole pool -> eval rows)
    fold = FoldData(fold=0, train_idx=np.arange(len(data.y)), val_idx=np.arange(len(y_eval)),
                    X_train=data.X, y_train=data.y, z_train=data.z,
                    X_val=X_eval, y_val=y_eval, z_val=z_eval,
                    minutes_val=minutes_eval, stay_tf=data.stay_tf)
    for name in TRIAGE_NAMES:
        out = triage_fit_predict(name, seed)(fold)
        records.append({"name": name, "kind": "baseline", "child": True,
                        "params": {**MODEL_PARAMS[name], "seed": seed},
                        "metrics": _triage_part(y_eval, out["triage_pred"], prefix)})
    for name in STAY_NAMES:
        out = stay_fit_predict(name, seed)(fold)
        records.append({"name": name, "kind": "baseline", "child": True,
                        "params": {**MODEL_PARAMS[name], "seed": seed},
                        "metrics": _stay_part(minutes_eval, out["stay_pred_z"], data.stay_tf, prefix)})

    return {"data": data, "train_cfg": train_cfg, "epochs": epochs, "fit": fit,
            "probs": probs, "z_pred": z_pred, "pred": pred, "y_eval": y_eval,
            "minutes_eval": minutes_eval, "X_eval": X_eval, "records": records}


# ----------------------------------------------------------- files / logs
def build_files(config, pool, eval_df, res, best, docs_dir: Path, work_dir: Path,
                prefix: str, label: str, run_id: str, seed: int, sat: int):
    """Create every artifact file of master 11.3. Returns (files, warnings)."""
    docs_dir, work_dir = Path(docs_dir), Path(work_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    data, main = res["data"], res["records"][0]
    y_eval, pred, probs = res["y_eval"], res["pred"], res["probs"]
    warnings = []

    files = dict(save_model_files(res["fit"].model, work_dir))
    joblib.dump(data.pre, work_dir / "preprocessor.joblib")
    files["preprocessor.joblib"] = work_dir / "preprocessor.joblib"
    schema = build_schema(pool, data.pre, data.stay_tf, sat, seed,
                          config["cleaning"]["stay_max_valid_min"])
    files["feature_schema.json"] = write_json(work_dir / "feature_schema.json", schema)
    committed = preprocessor_type(ROOT / "artifacts" / "preprocessor.joblib")
    if committed and committed != type(data.pre).__name__:
        warnings.append(f"committed preprocessor.joblib holds a {committed}, the new one holds "
                        f"a {type(data.pre).__name__} - check before the web app uses it")

    cm = confusion(y_eval, pred)
    files["confusion_matrix.png"] = plot_confusion(cm, docs_dir / "confusion_matrix.png",
                                                   f"{label} (n={len(y_eval)})")
    minutes_pred = data.stay_tf.inverse(res["z_pred"])
    files["stay_pred_vs_true.png"] = plot_stay(res["minutes_eval"], minutes_pred,
                                               docs_dir / "stay_pred_vs_true.png", label)
    report = docs_dir / "classification_report.txt"
    report.write_text(f"{label}\nMLflow run ID: {run_id}\n\n"
                      + classification_text(y_eval, pred), encoding="utf-8")
    files["classification_report.txt"] = report

    ci = bootstrap_ci_macro_f1(y_eval, pred, 1000, seed)
    median_rec = next(r for r in res["records"] if r["name"] == "median_stay")
    stay_cmp = stay_vs_median(main["metrics"][prefix + "stay_mae_min"],
                              median_rec["metrics"][prefix + "stay_mae_min"])
    write_results(docs_dir, res["records"], prefix, label, run_id, len(y_eval),
                  int((y_eval == 2).sum()), ci, stay_cmp, CV_FILES)
    write_error_analysis(docs_dir / "error_analysis.md",
                         error_table(eval_df, y_eval, pred, probs), label, run_id)

    info = {"model_name": "triagenet-mtl",
            "model_version_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "mlflow_run_id": run_id, "git_commit": git_commit(), "seed": seed,
            "evaluation_set": label, "n_train_rows": int(len(data.y)),
            "n_eval_rows": int(len(y_eval)), "n_features": int(data.X.shape[1]),
            "epochs": int(res["epochs"]), "hyper_parameters": res["records"][0]["params"],
            "metrics": finite_only(main["metrics"]),
            "stay_mae_min_for_app": float(main["metrics"][prefix + "stay_mae_min"]),
            "macro_f1_bootstrap_95ci": [ci[0], ci[1]], "disclaimer": DISCLAIMER}
    files["model_info.json"] = write_json(work_dir / "model_info.json", info)

    files["best_params.json"] = BEST_PARAMS_PATH
    for plot in ("optuna_history.png", "optuna_param_importance.png", "optuna_parallel.png"):
        files[plot] = ROOT / "docs" / plot
    files["requirements.txt"] = ROOT / "requirements.txt"
    missing = set(ARTIFACT_NAMES) - set(files)
    if missing:
        raise RuntimeError(f"artifact files not built: {sorted(missing)}")
    return files, warnings


def reload_logged_model(model_uri: str, input_example, expected) -> bool:
    """The MLflow logged model must load again and give the same output."""
    try:
        # MLflow 3 returns an exported (inference) graph: calling .eval() on it raises
        # NotImplementedError, and it is already in inference mode, so we just call it.
        loaded = mlflow.pytorch.load_model(model_uri)
        with torch.no_grad():
            out = loaded(torch.from_numpy(input_example)).detach().numpy()
        return bool(np.allclose(out, expected, atol=1e-5))
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        logger.warning("logged model reload failed: %r", exc)
        return False


def run_pipeline(config, pool, eval_df, best, ablation_epochs, prefix: str, label: str,
                 docs_dir: Path, work_dir: Path, repo_artifacts_dir: Path,
                 db_path=None, artifact_dir=None) -> dict:
    """Fit -> evaluate on eval_df -> report -> log to MLflow -> export -> verify."""
    seed = int(config["seed"])
    sat = int(config["cleaning"]["saturation_min_valid"])
    res = evaluate_models(pool, eval_df, best, config["nn_default"], ablation_epochs,
                          seed, sat, prefix)
    # raw numbers first: if a later step crashes, they are not lost
    raw = {r["name"]: finite_only(r["metrics"]) for r in res["records"]}
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    (Path(work_dir) / "raw_metrics.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")

    setup_mlflow(db_path=db_path, artifact_dir=artifact_dir)
    client = MlflowClient()
    checks = {}
    with mlflow.start_run(run_name="final_model", tags=run_tags("final", seed)) as run:
        run_id = run.info.run_id
        files, warnings = build_files(config, pool, eval_df, res, best, docs_dir, work_dir,
                                      prefix, label, run_id, seed, sat)
        main = res["records"][0]
        mlflow.log_params(main["params"])
        mlflow.log_params({"trial_number": int(best["trial_number"]),
                           "source_trial_run_id": best["mlflow_trial_run_id"],
                           "n_train_rows": int(len(res["data"].y)), "evaluation_set": label})
        mlflow.log_metrics(finite_only(main["metrics"]))
        for step, value in enumerate(res["fit"].history["train_loss"], start=1):
            mlflow.log_metric("train_loss", value, step=step)
        mlflow.set_tag("test_set_policy", "evaluated once" if prefix == "test_" else "dry run")
        for rec in res["records"]:
            if rec["child"]:
                log_child_run(prefix + rec["name"], "final", seed, rec["params"],
                              finite_only(rec["metrics"]))
        example_in = res["X_eval"][:5].astype(np.float32)
        wrapper = LoggedModel(res["fit"].model).eval()
        example_out = wrapper(torch.from_numpy(example_in)).detach().numpy()
    # Outside the `with` block on purpose: src/mlflow_artifacts.log_pytorch_model resumes
    # the run itself, and MLflow refuses a second (non-nested) active run.
    _, model_info = upload_to_mlflow(client, run_id, files, res["fit"].model,
                                     example_in, example_out)
    checks["logged_model_reload"] = reload_logged_model(model_info.model_uri,
                                                        example_in, example_out)
    checksums = copy_to_repo(client, run_id, repo_artifacts_dir)      # raises if not equal
    checks["copy_back_checksums_equal"] = True
    checks["roundtrip_same_predictions"] = roundtrip_check(repo_artifacts_dir, eval_df,
                                                           res["probs"], res["z_pred"])
    return {"run_id": run_id, "checks": checks, "warnings": warnings, "checksums": checksums,
            "records": res["records"], "label": label, "prefix": prefix,
            "docs_dir": Path(docs_dir), "work_dir": Path(work_dir),
            "repo_artifacts_dir": Path(repo_artifacts_dir), "n_eval": len(res["y_eval"])}


def print_summary(summary: dict):
    prefix = summary["prefix"]
    print("\n" + "=" * 70)
    print(summary["label"])
    print("MLflow run ID:", summary["run_id"], "| evaluation rows:", summary["n_eval"])
    print("-" * 70)
    print(f"{'model':<20}{prefix + 'macro_f1':>16}{prefix + 'crit_recall':>18}{'stay_mae_min':>14}")
    for rec in summary["records"]:
        m = rec["metrics"]
        f = lambda k: f"{m[prefix + k]:.3f}" if prefix + k in m else "n/a"  # noqa: E731
        mae = f"{m[prefix + 'stay_mae_min']:.1f}" if prefix + "stay_mae_min" in m else "n/a"
        print(f"{rec['name']:<20}{f('macro_f1'):>16}{f('critical_recall'):>18}{mae:>14}")
    print("-" * 70)
    for name, ok in summary["checks"].items():
        print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}")
    for warning in summary["warnings"]:
        print("WARNING:", warning)
    print("=" * 70)


# ------------------------------------------------------------------ modes
def dry_run(config, pool, best, ablation_epochs) -> dict:
    """Whole pipeline in a temp folder, evaluated on the POOL. Test rows are NOT read."""
    work = Path(tempfile.mkdtemp(prefix="triagenet_final_dryrun_"))
    summary = run_pipeline(config, pool, pool, best, ablation_epochs, prefix="pool_",
                           label="DRY RUN on the pool (in-sample) - NOT a test result",
                           docs_dir=work / "docs", work_dir=work / "staging",
                           repo_artifacts_dir=work / "repo_artifacts",
                           db_path=work / "mlflow.db", artifact_dir=work / "mlartifacts")
    summary["temp_folder"] = work
    return summary


def repro_check(config, pool, best) -> dict:
    """Train twice with seed 42 on the pool: weights and predictions must be identical."""
    seed = int(config["seed"])
    data = prepare_pool(pool, int(config["cleaning"]["saturation_min_valid"]))
    train_cfg, epochs = build_final_cfg(best, config["nn_default"])
    a = fit_fixed(data.X, data.y, data.z, train_cfg, epochs, seed)
    b = fit_fixed(data.X, data.y, data.z, train_cfg, epochs, seed)
    pa, za = predict(a.model, data.X)
    pb, zb = predict(b.model, data.X)
    return {"same_weights": states_equal(a.model, b.model),
            "same_history": a.history == b.history,
            "same_pool_predictions": bool(np.array_equal(np.asarray(pa), np.asarray(pb))
                                          and np.array_equal(np.asarray(za), np.asarray(zb)))}


def run_final(args) -> dict:
    """The single, guarded test evaluation."""
    if not args.yes_use_test_set:
        raise LockError("--final needs the explicit flag --yes-use-test-set")
    config = load_config()
    override = check_lock(LOCK_PATH, args.override_lock)       # guard 1: lock file
    ensure_git_ready()                                          # guard 2: clean git
    backup = backup_stores()                                    # guard 3: backup (P6-1)
    print("Backup written to:", backup)
    best = read_best_params()
    ablation_epochs = read_ablation_epochs()
    pool = load_pool(config)
    test_df = load_test_rows(config)       # first moment the test rows are read
    write_lock(LOCK_PATH, "started", None, override)   # from here on the test set counts as USED
    try:
        summary = run_pipeline(config, pool, test_df, best, ablation_epochs, prefix="test_",
                               label="FINAL TEST EVALUATION (single use)",
                               docs_dir=ROOT / "docs", work_dir=Path(tempfile.mkdtemp(prefix="triagenet_final_")),
                               repo_artifacts_dir=ROOT / "artifacts")
    except Exception:
        print("\n!!! The test set is marked USED (lock file written). Send the error to Claude; "
              "do NOT delete the lock file.", file=sys.stderr)
        raise
    write_lock(LOCK_PATH, "complete", summary["run_id"], override)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M7 final training and evaluation")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--repro-check", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--yes-use-test-set", action="store_true")
    parser.add_argument("--override-lock", default=None, metavar="REASON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        if args.final:
            summary = run_final(args)
            print_summary(summary)
            print("Test set status: USED ONCE, run ID", summary["run_id"])
            return 0 if all(summary["checks"].values()) else 1
        config = load_config()
        best = read_best_params()
        pool = load_pool(config)                       # pool rows only
        if args.dry_run:
            summary = dry_run(config, pool, best, read_ablation_epochs())
            print_summary(summary)
            print("Temp folder (can be deleted):", summary["temp_folder"])
            return 0 if all(summary["checks"].values()) else 1
        result = repro_check(config, pool, best)
        for name, ok in result.items():
            print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}")
        return 0 if all(result.values()) else 1
    except LockError as exc:
        print("STOPPED:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
