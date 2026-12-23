"""M7 - tables, plots and text reports for the final evaluation (P7-6, P7-13).

Pure functions: they receive predictions and write files. They never load data
and never decide which model is "best" (that was fixed before the test set).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no window needed
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

from src.evaluate import STAY_METRIC_NAMES, TRIAGE_METRIC_NAMES  # noqa: E402
from src.preprocess import INPUT_COLUMNS   # noqa: E402

CLASS_NAMES = ["Normal", "Urgent", "Critical"]
CLASSES = [0, 1, 2]


# ---------------------------------------------------------------- numbers
def confusion(y_true, y_pred) -> np.ndarray:
    """3x3 matrix, rows = true class, columns = predicted class."""
    return confusion_matrix(y_true, y_pred, labels=CLASSES)


def classification_text(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASS_NAMES,
                                 digits=3, zero_division=0)


def stay_vs_median(mae_model: float, mae_median: float) -> dict:
    """How much lower (+) or higher (-) the model's stay MAE is than the median baseline."""
    gain = (mae_median - mae_model) / mae_median * 100.0 if mae_median else float("nan")
    return {"mae_model": float(mae_model), "mae_median": float(mae_median),
            "improvement_pct": float(gain)}


def bootstrap_ci_macro_f1(y_true, y_pred, n_boot: int = 1000, seed: int = 42):
    """95 % percentile interval of macro-F1 from the stored predictions (no re-training)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        # classes that do not occur in this resample are skipped (not counted as F1 = 0)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ plots
def plot_confusion(cm: np.ndarray, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


def plot_stay(minutes_true, minutes_pred, path: Path, title: str) -> Path:
    """Predicted vs true ED stay (log axes because stays are very skewed)."""
    t = np.asarray(minutes_true, dtype=float)
    p = np.asarray(minutes_pred, dtype=float)
    ok = np.isfinite(t) & np.isfinite(p)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(np.clip(t[ok], 1, None), np.clip(p[ok], 1, None), s=10, alpha=0.5)
    lim = [1, max(10.0, float(np.nanmax(np.concatenate([t[ok], p[ok]]))) if ok.any() else 10.0)]
    ax.plot(lim, lim, "k--", linewidth=1, label="perfect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("true ED stay (min)")
    ax.set_ylabel("predicted ED stay (min)")
    ax.set_title(title, fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


# ----------------------------------------------------------- error analysis
def error_table(eval_df, y_true, y_pred, probs, max_rows: int = 10) -> pd.DataFrame:
    """A few misclassified patients; the worst error (Critical -> Normal) comes first."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = np.flatnonzero(y_true != y_pred)

    def priority(i):
        if y_true[i] == 2 and y_pred[i] == 0:
            return 0
        if y_true[i] == 2:
            return 1
        return 2

    chosen = sorted(wrong, key=lambda i: (priority(i), int(i)))[:max_rows]
    rows = []
    for i in chosen:
        row = {"row_position": int(i), "true": CLASS_NAMES[y_true[i]],
               "predicted": CLASS_NAMES[y_pred[i]],
               "p_normal": round(float(probs[i][0]), 3),
               "p_urgent": round(float(probs[i][1]), 3),
               "p_critical": round(float(probs[i][2]), 3)}
        for col in INPUT_COLUMNS:
            if col in eval_df.columns:
                row[col] = eval_df.iloc[i][col]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- markdown
def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def df_to_md(df: pd.DataFrame) -> str:
    return md_table(list(df.columns), df.astype(str).values.tolist())


def csv_as_md(path: Path):
    """Render a result CSV from M3-M5 exactly as it is (all columns); None if missing."""
    path = Path(path)
    return df_to_md(pd.read_csv(path)) if path.exists() else None


def _fmt(value, digits=3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def write_results(docs_dir: Path, records: list, prefix: str, label: str, run_id: str,
                  n_eval: int, n_critical: int, ci, stay_cmp: dict,
                  cv_files: dict) -> dict:
    """Write results_final_test.csv and .md. All numbers come from `records`."""
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    metric_names = TRIAGE_METRIC_NAMES + STAY_METRIC_NAMES
    rows_csv, rows_md = [], []
    for rec in records:
        values = [rec["metrics"].get(prefix + m) for m in metric_names]
        rows_csv.append({"model": rec["name"], "kind": rec["kind"],
                         **{prefix + m: v for m, v in zip(metric_names, values)}})
        rows_md.append([rec["name"], rec["kind"]] + [
            _fmt(v, 1 if m.startswith("stay_mae") or m.startswith("stay_rmse") else 3)
            for m, v in zip(metric_names, values)])
    pd.DataFrame(rows_csv).to_csv(docs_dir / "results_final_test.csv", index=False)

    parts = [f"# Final evaluation - {label}", "",
             f"- MLflow run ID: `{run_id}`",
             f"- Evaluation rows: {n_eval} (truly Critical: {n_critical})",
             f"- Metric prefix in this table: `{prefix}`", "",
             md_table(["model", "kind"] + metric_names, rows_md), ""]
    if stay_cmp:
        word = "lower" if stay_cmp["improvement_pct"] >= 0 else "higher"
        parts += [f"**Stay MAE vs median baseline:** model {stay_cmp['mae_model']:.1f} min, "
                  f"median baseline {stay_cmp['mae_median']:.1f} min "
                  f"({abs(stay_cmp['improvement_pct']):.1f} % {word}).", ""]
    if ci:
        parts += [f"**Bootstrap 95 % interval of macro-F1 (model of record):** "
                  f"[{ci[0]:.3f}, {ci[1]:.3f}] (1000 resamples of the stored predictions, seed 42).", ""]
    parts += ["## How to read this honestly",
              f"- Small evaluation set ({n_eval} rows, {n_critical} Critical): every number is noisy.",
              "- Compare differences with the CV standard deviations below before claiming a win.",
              "- Stay time depends on facts unknown at triage (tests, beds, disposition): "
              "expect a noisy stay estimate.",
              "- The test set was evaluated once; nothing was tuned or selected after seeing it.", ""]
    for title, path in cv_files.items():
        table = csv_as_md(path)
        if table:
            parts += [f"## CV reference: {title}", "", table, ""]
    (docs_dir / "results_final_test.md").write_text("\n".join(parts), encoding="utf-8")
    return {"csv": docs_dir / "results_final_test.csv", "md": docs_dir / "results_final_test.md"}


def write_error_analysis(path: Path, table: pd.DataFrame, label: str, run_id: str) -> Path:
    text = [f"# Error analysis - {label}", "", f"MLflow run ID: `{run_id}`", "",
            "Misclassified patients of the model of record (worst error first). "
            "`row_position` is the row inside the evaluation set. The dataset is public "
            "and contains no names or IDs.", ""]
    text.append(df_to_md(table) if len(table) else "No misclassified patients.")
    Path(path).write_text("\n".join(text) + "\n", encoding="utf-8")
    return Path(path)
