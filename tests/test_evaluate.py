import numpy as np
import pytest

from src.evaluate import stay_metrics, summarize, triage_metrics, with_prefix
from src.preprocess import StayTransform


def test_triage_metrics_perfect():
    y = [0, 1, 2, 2, 0, 1]
    m = triage_metrics(y, y)
    assert m["macro_f1"] == 1.0 and m["triage_accuracy"] == 1.0
    assert m["critical_recall"] == 1.0 and m["critical_missed_as_normal"] == 0


def test_triage_metrics_known_confusion():
    m = triage_metrics([2, 2, 1, 0], [0, 2, 1, 0])
    assert m["triage_accuracy"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx(7 / 9)
    assert m["balanced_accuracy"] == pytest.approx(5 / 6)
    assert m["critical_recall"] == pytest.approx(0.5)
    assert m["critical_precision"] == pytest.approx(1.0)
    assert m["critical_missed_as_normal"] == 1


def test_triage_metrics_no_critical_in_truth():
    m = triage_metrics([0, 1, 1], [0, 1, 2])
    assert np.isnan(m["critical_recall"])
    assert m["critical_precision"] == 0.0


def test_triage_metrics_no_critical_predicted():
    m = triage_metrics([2, 1, 0], [1, 1, 0])
    assert m["critical_precision"] == 0.0 and m["critical_recall"] == 0.0
    assert m["critical_missed_as_normal"] == 0


def test_stay_metrics_perfect_and_nan_ignored():
    tf = StayTransform().fit([10, 100, 1000, 10000])
    true = np.array([10, 100, np.nan, 1000])
    m = stay_metrics(true, tf.transform(true), tf)
    assert m["stay_mae_min"] == pytest.approx(0, abs=1e-6)
    assert m["stay_rmse_min"] == pytest.approx(0, abs=1e-6)
    assert m["stay_r2_log"] == pytest.approx(1.0)


def test_stay_metrics_mean_prediction_gives_r2_zero():
    tf = StayTransform().fit([10, 100, 1000, 10000])
    m = stay_metrics([10, 100, 1000, 10000], np.zeros(4), tf)   # z = 0 means "predict the mean log"
    assert m["stay_r2_log"] == pytest.approx(0.0, abs=1e-9)


def test_stay_prediction_is_never_negative():
    tf = StayTransform().fit([10, 100, 1000, 10000])
    m = stay_metrics([100], [-50.0], tf)     # absurdly low prediction -> clipped to 0 minutes
    assert m["stay_mae_min"] == pytest.approx(100.0)


def test_summarize_mean_std_and_nan():
    s = summarize([{"a": 1.0}, {"a": 3.0}])
    assert s["cv_a"] == 2.0 and s["cv_a_std"] == 1.0
    s2 = summarize([{"a": float("nan")}, {"a": 4.0}])
    assert s2["cv_a"] == 4.0


def test_with_prefix():
    assert with_prefix({"macro_f1": 0.5}, "test_") == {"test_macro_f1": 0.5}