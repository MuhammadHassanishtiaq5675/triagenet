"""Tests for src/export_onnx.py and the ONNX back-end of src/inference.py (M8a).
Skipped automatically if onnxruntime is not installed. Exports go to a TEMP folder:
the real artifacts/ files are never touched."""
import shutil

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("torch")

from src.data import load_config                                    # noqa: E402
from src.export_onnx import TOLERANCE, check_equal, export_model    # noqa: E402
from src.inference import ARTIFACTS_DIR, _run_model, load_bundle    # noqa: E402
from src.preprocess import INPUT_COLUMNS, load_pool                 # noqa: E402

FILES = ["model.pt", "model_config.json", "preprocessor.joblib",
         "feature_schema.json", "model_info.json"]


@pytest.fixture(scope="module")
def onnx_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx_artifacts")
    for f in FILES:
        shutil.copy(ARTIFACTS_DIR / f, d / f)
    export_model(d)
    return d


def test_onnx_file_is_created_and_equals_pytorch(onnx_dir):
    assert (onnx_dir / "model.onnx").is_file()
    assert check_equal(onnx_dir) < TOLERANCE


def test_both_backends_agree_on_pool_rows(onnx_dir):
    rows = load_pool(load_config())[INPUT_COLUMNS].head(30).to_dict("records")
    p_t, z_t = _run_model(load_bundle(onnx_dir, backend="torch"), rows)
    p_o, z_o = _run_model(load_bundle(onnx_dir, backend="onnx"), rows)
    np.testing.assert_allclose(p_o, p_t, atol=TOLERANCE)
    np.testing.assert_allclose(z_o, z_t, atol=TOLERANCE)


def test_onnx_backend_handles_one_and_many_rows(onnx_dir):
    rows = load_pool(load_config())[INPUT_COLUMNS].head(7).to_dict("records")
    bundle = load_bundle(onnx_dir, backend="onnx")
    p1, _ = _run_model(bundle, rows[:1])
    p7, _ = _run_model(bundle, rows)
    assert p1.shape == (1, 3) and p7.shape == (7, 3)
    np.testing.assert_allclose(p7[:1], p1, atol=1e-6)


def test_export_does_not_overwrite_without_force(onnx_dir):
    with pytest.raises(FileExistsError):
        export_model(onnx_dir, force=False)
