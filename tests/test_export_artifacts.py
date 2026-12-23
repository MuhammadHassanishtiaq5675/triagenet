"""Tests for src/export_artifacts.py (M7, P7-9 / P7-10). Temporary stores only."""
import joblib
import numpy as np
import torch
from mlflow.tracking import MlflowClient

from src.data import load_config
from src.export_artifacts import (APP_FILES, ARTIFACT_NAMES, LoggedModel, copy_to_repo,
                                  finite_only, load_model_for_inference, roundtrip_check,
                                  save_model_files, write_json)
from src.final_fit import fit_fixed, prepare_pool
from src.mlflow_artifacts import log_final_files
from src.model import MultiTaskNet
from src.preprocess import load_pool
from src.tracking import setup_mlflow
from src.train import predict


def test_saved_model_loads_with_weights_only_and_matches(tmp_path):
    model = MultiTaskNet(20, hidden_dim=16, n_layers=2, dropout=0.1).eval()
    save_model_files(model, tmp_path)
    torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)   # must not raise
    loaded = load_model_for_inference(tmp_path)
    x = torch.randn(7, 20)
    for a, b in zip(model(x), loaded(x)):
        assert torch.allclose(a, b)


def test_logged_model_wrapper_returns_probabilities_and_stay():
    model = MultiTaskNet(20, hidden_dim=8, n_layers=1).eval()
    out = LoggedModel(model).eval()(torch.randn(5, 20))
    assert out.shape == (5, 4)
    assert torch.allclose(out[:, :3].sum(dim=1), torch.ones(5), atol=1e-5)


def test_finite_only_drops_nan_and_text():
    assert finite_only({"a": 1.0, "b": float("nan"), "c": "x", "d": 2}) == {"a": 1.0, "d": 2.0}


def test_copy_to_repo_gives_identical_files(tmp_path):
    setup_mlflow(db_path=tmp_path / "m.db", artifact_dir=tmp_path / "art")
    src_dir = tmp_path / "src_files"
    src_dir.mkdir()
    files = {}
    for name in APP_FILES:
        files[name] = write_json(src_dir / name, {"name": name}) if name.endswith(".json") \
            else (src_dir / name)
        if not name.endswith(".json"):
            files[name].write_bytes(name.encode())
    import mlflow
    with mlflow.start_run() as run:
        client = MlflowClient()
        log_final_files(client, run.info.run_id, files, required=list(files))
    dest = tmp_path / "repo_artifacts"
    sums = copy_to_repo(client, run.info.run_id, dest)
    assert set(sums) == set(APP_FILES)
    for name in APP_FILES:
        assert (dest / name).read_bytes() == files[name].read_bytes()


def test_roundtrip_check_detects_same_and_different_predictions(tmp_path):
    pool = load_pool(load_config()).iloc[:300]
    data = prepare_pool(pool, 50)
    cfg = {"lr": 0.01, "weight_decay": 0.0, "hidden_dim": 16, "n_layers": 1, "dropout": 0.0,
           "batch_size": 64, "lambda_stay": 1.0, "class_weight_power": 0.5}
    fit = fit_fixed(data.X, data.y, data.z, cfg, 3, 42)
    save_model_files(fit.model, tmp_path)
    joblib.dump(data.pre, tmp_path / "preprocessor.joblib")
    probs, z = predict(fit.model, data.X)
    assert roundtrip_check(tmp_path, pool, probs, z)
    assert not roundtrip_check(tmp_path, pool, np.asarray(probs)[::-1], z)


def test_artifact_names_contain_every_app_file():
    assert set(APP_FILES) <= set(ARTIFACT_NAMES)
    assert len(ARTIFACT_NAMES) == len(set(ARTIFACT_NAMES))
