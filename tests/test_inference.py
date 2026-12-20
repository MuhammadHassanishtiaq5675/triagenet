"""Tests for src/inference.py (M8a). Uses the committed artifacts/ files and the
POOL rows only (load_pool never returns test rows). No test-set use."""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.inference import (ARTIFACTS_DIR, CLASS_NAMES, DISCLAIMER, InvalidInput,
                           PredictionError, _run_model, get_app_info, load_bundle, predict)
from src.validation import SATURATION_MIN_VALID

ROOT = Path(__file__).resolve().parents[1]
GOOD = {
    "Sex": 2, "Age": 55, "Patients number per hour": 8, "Arrival mode": 3,
    "Injury": 1, "Mental": 1, "Pain": 1, "NRS_pain": 5, "SBP": 130, "DBP": 80,
    "HR": 90, "RR": 18, "BT": 36.8, "Saturation": 97,
}


def make(**changes):
    p = dict(GOOD)
    p.update(changes)
    return p


def test_output_keys_types_and_values():
    out = predict(GOOD)
    assert set(out) == {"triage_class", "triage_label", "probabilities", "stay_minutes",
                        "stay_typical_error_min", "warnings", "out_of_range",
                        "spo2_measured", "model_version_date"}
    probs = out["probabilities"]
    assert list(probs) == CLASS_NAMES
    assert abs(sum(probs.values()) - 1.0) < 1e-5
    assert out["triage_class"] == int(np.argmax(list(probs.values())))
    assert out["triage_label"] == CLASS_NAMES[out["triage_class"]]
    assert isinstance(out["stay_minutes"], int) and out["stay_minutes"] >= 0
    assert out["spo2_measured"] is True


def test_same_input_same_output():
    assert predict(GOOD) == predict(GOOD)


def test_app_output_equals_training_code_output():
    """Same probabilities and stay score as the training-side code (pool rows only)."""
    from src.data import load_config
    from src.export_artifacts import load_model_for_inference
    from src.preprocess import INPUT_COLUMNS, load_pool, to_dataframe, transform
    from src.train import predict as train_predict

    pool = load_pool(load_config())
    rows = pool[INPUT_COLUMNS].head(25).to_dict("records")
    pre = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    model = load_model_for_inference(ARTIFACTS_DIR)
    exp_p, exp_z = train_predict(model, transform(pre, to_dataframe(rows)))
    got_p, got_z = _run_model(load_bundle(), rows)
    np.testing.assert_allclose(got_p, np.asarray(exp_p), atol=1e-5)   # onnx vs torch: < 1e-5 (spec P8-3)
    np.testing.assert_allclose(got_z, np.asarray(exp_z), atol=1e-5)


def test_missing_spo2_and_no_pain_are_handled():
    a = predict(make(Pain=0, NRS_pain=9, Saturation=None))
    b = predict(make(Pain=0, NRS_pain=1, Saturation=None))     # NRS is ignored when Pain = 0
    assert a["spo2_measured"] is False
    assert a["probabilities"] == b["probabilities"] and a["stay_minutes"] == b["stay_minutes"]
    assert all(np.isfinite(list(a["probabilities"].values())))


def test_arrival_6_is_merged_like_5_inside_the_preprocessor():
    bundle = load_bundle()
    p5, z5 = _run_model(bundle, [make(**{"Arrival mode": 5})])
    p6, z6 = _run_model(bundle, [make(**{"Arrival mode": 6})])
    np.testing.assert_allclose(p5, p6, atol=1e-7)
    np.testing.assert_allclose(z5, z6, atol=1e-7)


def test_invalid_input_raises_with_friendly_errors():
    with pytest.raises(InvalidInput) as exc:
        predict(make(HR=-1))
    assert exc.value.errors and exc.value.errors[0]["field"] == "HR"
    with pytest.raises(InvalidInput):
        predict(make(Age=15))
    with pytest.raises(InvalidInput):
        predict("not a dict")


def test_out_of_training_range_gives_warning_but_prediction():
    out = predict(make(Age=99))
    assert out["out_of_range"] is True
    assert any("Age" in w and "outside the training range" in w for w in out["warnings"])


def test_app_imports_no_mlflow_optuna_or_export_module():
    code = ("import sys, src.inference\n"
            "bad=[m for m in ('mlflow','optuna','src.export_artifacts','src.tracking') if m in sys.modules]\n"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_torch_loader_is_safe_and_backend_is_known():
    source = (ROOT / "src" / "inference.py").read_text(encoding="utf-8")
    assert "weights_only=True" in source
    assert load_bundle().backend in ("onnx", "torch")


@pytest.mark.skipif(not (ARTIFACTS_DIR / "model.onnx").exists(), reason="model.onnx not exported yet")
def test_app_runs_without_torch_when_onnx_is_used():
    pytest.importorskip("onnxruntime")
    code = (
        "import sys, os\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ImportError('torch is blocked in this test')\n"
        "sys.meta_path.insert(0, _Block())\n"
        "os.environ['TRIAGENET_BACKEND'] = 'onnx'\n"
        "from src.inference import predict\n"
        "g = {'Sex':2,'Age':55,'Patients number per hour':8,'Arrival mode':3,'Injury':1,'Mental':1,"
        "'Pain':1,'NRS_pain':5,'SBP':130,'DBP':80,'HR':90,'RR':18,'BT':36.8,'Saturation':97}\n"
        "out = predict(g)\n"
        "assert 'torch' not in sys.modules\n"
        "print(out['triage_label'])")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_app_info_numbers_come_from_model_info_json():
    info = get_app_info()
    raw = json.loads((ARTIFACTS_DIR / "model_info.json").read_text(encoding="utf-8"))
    assert info["stay_mae_min"] == raw["stay_mae_min_for_app"]
    assert info["metrics"]["macro_f1"] == raw["metrics"]["test_macro_f1"]
    assert info["n_train_rows"] == raw["n_train_rows"]
    assert info["macro_f1_ci"] == raw["macro_f1_bootstrap_95ci"]


def test_disclaimer_has_exact_master_wording():
    assert DISCLAIMER == ("Educational prototype — not for real clinical use. Trained on a small "
                          "public dataset from two Korean emergency departments (KTAS), "
                          "simplified to 3 levels.")
    assert get_app_info()["disclaimer"] == DISCLAIMER


def test_values_far_outside_training_range_still_predict_with_warning():
    out = predict(make(Age=120, **{"Patients number per hour": 40}, HR=190))
    assert out["out_of_range"] is True and len(out["warnings"]) >= 3
    assert all("may be less reliable" in w for w in out["warnings"])
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-5


def test_absurd_numbers_give_finite_answer_or_clean_error():
    try:
        out = predict(make(Age=10 ** 30, SBP=1e300, HR=1e308))
    except PredictionError:
        return                                       # clean refusal is fine
    assert np.isfinite(list(out["probabilities"].values())).all()
    assert out["stay_minutes"] >= 0


def test_saturation_rule_is_same_as_in_the_schema():
    schema = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    assert SATURATION_MIN_VALID == schema["saturation_min_valid"]
    low = predict(make(Saturation=30))
    missing = predict(make(Saturation=None))
    assert low["spo2_measured"] is False
    assert low["probabilities"] == missing["probabilities"]      # 30 is treated as missing
