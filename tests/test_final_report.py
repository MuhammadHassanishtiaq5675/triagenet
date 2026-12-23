"""Tests for src/final_report.py (M7, P7-6 / P7-13). Pure functions, no data files needed."""
import numpy as np
import pandas as pd

from src.final_report import (bootstrap_ci_macro_f1, classification_text, confusion,
                              error_table, md_table, plot_confusion, plot_stay,
                              stay_vs_median, write_error_analysis, write_results)

Y_TRUE = np.array([0, 0, 1, 1, 2, 2, 2, 0])
Y_PRED = np.array([0, 1, 1, 1, 0, 2, 1, 0])


def test_confusion_counts_rows_true_columns_predicted():
    cm = confusion(Y_TRUE, Y_PRED)
    assert cm.shape == (3, 3)
    assert cm[2, 0] == 1 and cm[2, 2] == 1 and cm[2, 1] == 1
    assert cm.sum() == len(Y_TRUE)


def test_classification_text_has_all_class_names():
    text = classification_text(Y_TRUE, Y_PRED)
    for name in ("Normal", "Urgent", "Critical"):
        assert name in text


def test_stay_vs_median_sign_and_value():
    better = stay_vs_median(900.0, 1000.0)
    worse = stay_vs_median(1100.0, 1000.0)
    assert round(better["improvement_pct"], 6) == 10.0
    assert worse["improvement_pct"] < 0


def test_bootstrap_ci_is_ordered_and_perfect_predictions_give_one():
    lo, hi = bootstrap_ci_macro_f1(Y_TRUE, Y_PRED, n_boot=200, seed=42)
    assert 0.0 <= lo <= hi <= 1.0
    assert bootstrap_ci_macro_f1(Y_TRUE, Y_TRUE, n_boot=50, seed=42) == (1.0, 1.0)
    assert bootstrap_ci_macro_f1(Y_TRUE, Y_PRED, 200, 42) == (lo, hi)      # same seed


def test_error_table_puts_critical_missed_as_normal_first():
    df = pd.DataFrame({"Age": range(len(Y_TRUE)), "Sex": 1})
    probs = np.full((len(Y_TRUE), 3), 1 / 3)
    table = error_table(df, Y_TRUE, Y_PRED, probs, max_rows=10)
    assert table.iloc[0]["true"] == "Critical" and table.iloc[0]["predicted"] == "Normal"
    assert len(table) == int((Y_TRUE != Y_PRED).sum())
    assert "Age" in table.columns


def test_plots_are_written(tmp_path):
    cm = confusion(Y_TRUE, Y_PRED)
    p1 = plot_confusion(cm, tmp_path / "cm.png", "title")
    p2 = plot_stay([10, 100, np.nan, 1000], [20, 80, 5, 900], tmp_path / "stay.png", "title")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0


def test_write_results_contains_run_id_and_only_given_numbers(tmp_path):
    records = [{"name": "m", "kind": "model of record",
                "metrics": {"test_macro_f1": 0.5, "test_stay_mae_min": 1234.5}},
               {"name": "b", "kind": "baseline", "metrics": {"test_macro_f1": 0.25}}]
    out = write_results(tmp_path, records, "test_", "label", "RUN123", 254, 49, (0.4, 0.6),
                        stay_vs_median(1200.0, 1300.0), {"cv": tmp_path / "missing.csv"})
    text = out["md"].read_text(encoding="utf-8")
    assert "RUN123" in text and "0.500" in text and "1234.5" in text and "n/a" in text
    csv = pd.read_csv(out["csv"])
    assert list(csv["model"]) == ["m", "b"]


def test_error_analysis_and_md_table(tmp_path):
    table = pd.DataFrame({"row_position": [3], "true": ["Critical"]})
    path = write_error_analysis(tmp_path / "e.md", table, "label", "RUN9")
    assert "RUN9" in path.read_text(encoding="utf-8")
    assert md_table(["a", "b"], [[1, 2]]).count("|") >= 6
