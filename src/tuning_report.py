"""src/tuning_report.py - plots, best_params.json and the results table of the Optuna study.

Plots are drawn with matplotlib (PNG). If plotly happens to be installed, optuna's own HTML
plots are written too (N5-b). Every step is wrapped so that a plot problem never loses the study.
"""
import json
import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import optuna.importance  # noqa: E402
import pandas as pd  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

from src.data import ROOT  # noqa: E402
from src.search_space import PARAM_NAMES, SEARCH_SPACE  # noqa: E402
from src.study_utils import count_states, trial_rows  # noqa: E402

logger = logging.getLogger(__name__)


def _pm(mean, std, digits=3):
    """'mean ± std' text; 'n/a' if the mean is missing."""
    if mean is None or mean != mean:
        return "n/a"
    if std is None or std != std:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} \u00b1 {std:.{digits}f}"


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_best_params(best, study_name, seed, path):
    """best_params.json: the 8 tuned values + epochs + score + where it came from (M7 reads this)."""
    summary = best.user_attrs.get("summary", {})
    data = {name: best.params[name] for name in PARAM_NAMES}
    data.update({"epochs": int(best.user_attrs["epochs"]), "cv_macro_f1": float(best.value),
                 "cv_macro_f1_std": summary.get("cv_macro_f1_std"), "study_name": study_name,
                 "trial_number": best.number, "seed": seed,
                 "mlflow_trial_run_id": best.user_attrs.get("mlflow_run_id")})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def plot_history(study, path):
    """Score of every COMPLETE trial and the best score so far."""
    done = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not done:
        return None
    xs, ys = [t.number for t in done], [t.value for t in done]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(xs, ys, label="trial (5-fold CV mean)")
    ax.plot(xs, np.maximum.accumulate(ys), color="tab:red", label="best so far")
    ax.set_xlabel("trial number")
    ax.set_ylabel("cv_macro_f1")
    ax.set_title(f"Optimisation history ({len(done)} complete, {count_states(study)['PRUNED']} pruned)")
    ax.legend()
    return _save(fig, path)


def plot_importances(study, path):
    """Which hyper-parameter mattered most (optuna fANOVA). None if it cannot be computed."""
    try:
        imp = optuna.importance.get_param_importances(study)
    except Exception as exc:
        logger.warning("parameter importance not computed: %s", exc)
        return None
    names = list(imp)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, [imp[n] for n in names])
    ax.set_xlabel("importance (fANOVA)")
    ax.set_title("Hyper-parameter importance")
    return _save(fig, path)


def _norm(name, value):
    """Map a value to 0..1 inside its search range (log scale for log parameters)."""
    spec = SEARCH_SPACE[name]
    lo, hi = (min(spec[1]), max(spec[1])) if spec[0] == "categorical" else (spec[1], spec[2])
    if spec[0] == "float_log":
        value, lo, hi = math.log10(value), math.log10(lo), math.log10(hi)
    return (value - lo) / (hi - lo)


def plot_parallel(study, path):
    """Parallel-coordinate plot: one line per COMPLETE trial, colour = score."""
    done = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not done:
        return None
    vals = np.array([t.value for t in done])
    span = vals.max() - vals.min()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    cmap = plt.get_cmap("viridis")
    for t, v in zip(done, vals):
        score = (v - vals.min()) / span if span > 0 else 0.5
        ys = [_norm(n, t.params[n]) for n in PARAM_NAMES] + [score]
        ax.plot(range(len(ys)), ys, color=cmap(score), alpha=0.7)
    ax.set_xticks(range(len(PARAM_NAMES) + 1))
    ax.set_xticklabels(PARAM_NAMES + ["cv_macro_f1"], rotation=25, ha="right")
    ax.set_ylabel("position inside search range (0..1)")
    ax.set_title("Parallel coordinates (yellow = better score)")
    return _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_plotly_html(study, out_dir):
    """Optuna's own HTML plots, only if plotly is installed. Returns the written files."""
    try:
        import plotly  # noqa: F401
    except ImportError:
        return []
    out_dir = Path(out_dir)
    figs = {"optuna_history.html": optuna.visualization.plot_optimization_history,
            "optuna_param_importance.html": optuna.visualization.plot_param_importances,
            "optuna_parallel.html": optuna.visualization.plot_parallel_coordinate}
    written = []
    for name, fn in figs.items():
        try:
            fn(study).write_html(str(out_dir / name))
            written.append(out_dir / name)
        except Exception as exc:
            logger.warning("%s not written: %s", name, exc)
    return written


def _csv_rows(path, key):
    try:
        return {str(r[key]): r for r in pd.read_csv(path).to_dict("records")}
    except Exception:
        return {}


def write_results(study, best, parent_run_id, runtime_s, seed, out_dir):
    """docs/results_tuning_cv.md and .csv: default vs tuned, references, all trials."""
    out_dir = Path(out_dir)
    rows = trial_rows(study)
    default = next((r for r in rows if r["trial"] == 0 and r["state"] == "COMPLETE"), None)
    best_row = next(r for r in rows if r["trial"] == best.number)
    counts = count_states(study)

    def cell(row, key, digits=3):
        if row is None:
            return "n/a"
        s = row["summary"]
        return _pm(s.get(key), s.get(key + "_std"), digits)

    def missed(row):
        v = None if row is None else row["summary"].get("cv_critical_missed_as_normal_total")
        return "n/a" if v is None else f"{v:.0f}"

    metric_rows = [("macro_f1", "cv_macro_f1", 3), ("critical_recall", "cv_critical_recall", 3),
                   ("triage_accuracy", "cv_triage_accuracy", 3), ("stay_mae_min", "cv_stay_mae_min", 1)]
    cmp_rows = [[m, cell(default, k, d), cell(best_row, k, d)] for m, k, d in metric_rows]
    cmp_rows.append(["critical_missed_as_normal (total over pool)", missed(default), missed(best_row)])
    cmp_rows.append(["trial number", "0", str(best.number)])
    cmp_rows.append(["MLflow run", str(default["run_id"])[:8] if default else "n/a", str(best_row["run_id"])[:8]])

    base = _csv_rows(ROOT / "docs" / "results_baselines_cv.csv", "model")
    abl = _csv_rows(ROOT / "docs" / "results_ablation_cv.csv", "variant")
    refs = []
    for label, row in (("logreg (baseline)", base.get("logreg")), ("rf (baseline)", base.get("rf")),
                       ("NN triage_only (default config)", abl.get("triage_only")),
                       ("NN multitask_default (M4 ablation)", abl.get("multitask_default"))):
        if row:
            refs.append([label, _pm(row.get("cv_macro_f1"), row.get("cv_macro_f1_std")),
                         _pm(row.get("cv_critical_recall"), row.get("cv_critical_recall_std")),
                         str(row.get("run_id"))[:8]])

    complete = sorted([r for r in rows if r["state"] == "COMPLETE"], key=lambda r: -r["value"])[:10]
    top_rows = [[r["trial"], _pm(r["value"], r["summary"].get("cv_macro_f1_std")),
                 cell(r, "cv_critical_recall"), cell(r, "cv_stay_mae_min", 1), r["epochs"],
                 f"{r['lr']:.5f}", f"{r['weight_decay']:.6f}", r["hidden_dim"], r["n_layers"],
                 f"{r['dropout']:.2f}", r["batch_size"], f"{r['lambda_stay']:.3f}",
                 f"{r['class_weight_power']:.2f}"] for r in complete]

    diff_to_ablation = None
    if default is not None and abl.get("multitask_default"):
        diff_to_ablation = float(default["value"]) - float(abl["multitask_default"]["cv_macro_f1"])

    facts = []
    if default is not None:
        diff = best.value - default["value"]
        std = default["summary"].get("cv_macro_f1_std")
        facts.append(f"- Tuned minus default CV macro-F1: {diff:+.4f}.")
        if std is not None:
            facts.append(f"- Fold std of the default config: {std:.4f}; the difference is "
                         f"{'smaller' if abs(diff) < std else 'larger'} than one fold std.")
    if diff_to_ablation is not None:
        facts.append(f"- Trial 0 (default) minus M4 ablation multitask_default macro-F1: {diff_to_ablation:+.6f} "
                     "(should be about 0 if training is reproducible).")

    runtime_text = "not measured in this session" if runtime_s is None else f"{runtime_s / 60:.1f} min"
    md = (f"# Optuna tuning, 5-fold CV on the pool (1013 rows), seed {seed}\n\n"
          f"MLflow parent run: `{parent_run_id}` (experiment triagenet, stage tuning). "
          f"Study `{best_row and 'triagenet_mtl'}`: {counts['COMPLETE']} COMPLETE, {counts['PRUNED']} PRUNED, "
          f"{counts['FAIL']} FAIL trials. Runtime of the last session: {runtime_text}. "
          "Test set NOT used.\n\n"
          "## Default vs tuned (mean \u00b1 std over 5 folds)\n\n"
          + _md_table(["metric", "default (trial 0)", "tuned (best trial)"], cmp_rows) + "\n\n"
          + "\n".join(facts) + "\n\n"
          "Caution: the best trial was chosen out of many on the SAME cross-validation folds, so its "
          "CV score is optimistically biased. Fold std is 0.03-0.05, so small gains are within noise. "
          "The unbiased number is the single test evaluation in M7.\n\n"
          "## Reference rows (default config, not tuned)\n\n"
          + _md_table(["model", "cv_macro_f1", "cv_critical_recall", "run"], refs) + "\n\n"
          "## Top 10 trials by cv_macro_f1\n\n"
          + _md_table(["trial", "cv_macro_f1", "critical_recall", "stay_mae_min", "epochs", "lr", "weight_decay",
                       "hidden_dim", "n_layers", "dropout", "batch_size", "lambda_stay", "class_weight_power"],
                      top_rows) + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, csv_path = out_dir / "results_tuning_cv.md", out_dir / "results_tuning_cv.csv"
    md_path.write_text(md, encoding="utf-8")
    records = []
    for r in rows:
        s = r["summary"]
        records.append({"trial": r["trial"], "state": r["state"], "cv_macro_f1": r["value"],
                        "cv_macro_f1_std": s.get("cv_macro_f1_std"),
                        "cv_critical_recall": s.get("cv_critical_recall"),
                        "cv_triage_accuracy": s.get("cv_triage_accuracy"),
                        "cv_stay_mae_min": s.get("cv_stay_mae_min"), "epochs": r["epochs"],
                        "seconds": r["seconds"], **{n: r.get(n) for n in PARAM_NAMES},
                        "mlflow_run_id": r["run_id"]})
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return {"md": md_path, "csv": csv_path, "default_vs_ablation_diff": diff_to_ablation}


def write_all(study, best, study_name, seed, parent_run_id, runtime_s, best_params_path, docs_dir):
    """Write every report file. Returns (list of written files, info dict)."""
    docs_dir = Path(docs_dir)
    files, info = [], {}
    steps = [("best_params", lambda: write_best_params(best, study_name, seed, best_params_path)),
             ("history", lambda: plot_history(study, docs_dir / "optuna_history.png")),
             ("importance", lambda: plot_importances(study, docs_dir / "optuna_param_importance.png")),
             ("parallel", lambda: plot_parallel(study, docs_dir / "optuna_parallel.png"))]
    for name, step in steps:
        try:
            out = step()
            if out:
                files.append(out)
        except Exception as exc:
            logger.warning("report step %s failed: %s", name, exc)
    try:
        files += write_plotly_html(study, docs_dir)
        res = write_results(study, best, parent_run_id, runtime_s, seed, docs_dir)
        files += [res["md"], res["csv"]]
        info["default_vs_ablation_diff"] = res["default_vs_ablation_diff"]
    except Exception as exc:
        logger.warning("report step results failed: %s", exc)
    return files, info