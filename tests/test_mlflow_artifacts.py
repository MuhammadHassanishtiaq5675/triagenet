"""Tests for src/mlflow_artifacts.py — temp MLflow store only."""
import pytest
from mlflow.tracking import MlflowClient

from src import mlflow_artifacts as ma


@pytest.fixture()
def setup(tmp_path):
    client = MlflowClient(tracking_uri="sqlite:///" + (tmp_path / "t.db").as_posix())
    exp = client.create_experiment("t", artifact_location=(tmp_path / "art").as_posix())
    run = client.create_run(exp)
    src_dir = tmp_path / "src_files"
    src_dir.mkdir()
    files = {}
    for n in ma.FINAL_FILES:
        p = src_dir / n
        p.write_text(f"content of {n}")
        files[n] = p
    return client, run.info.run_id, files, tmp_path


def test_log_and_copy_back_same_checksums(setup):
    client, rid, files, tmp = setup
    ma.log_final_files(client, rid, files)
    out = ma.copy_back(client, rid, tmp / "repo_artifacts")
    for n in ma.FINAL_FILES:
        assert out[n] == ma.sha256_file(files[n])
    assert all(ma.verify_same(client, rid, tmp / "repo_artifacts").values())


def test_missing_required_file_raises(setup):
    client, rid, files, _ = setup
    files.pop("model.pt")
    with pytest.raises(FileNotFoundError, match="model.pt"):
        ma.log_final_files(client, rid, files)


def test_changed_repo_file_is_detected(setup):
    client, rid, files, tmp = setup
    ma.log_final_files(client, rid, files)
    ma.copy_back(client, rid, tmp / "repo")
    (tmp / "repo" / "model.pt").write_text("tampered")
    assert ma.verify_same(client, rid, tmp / "repo")["model.pt"] is False


def test_copy_back_keeps_previous_version(setup):
    client, rid, files, tmp = setup
    ma.log_final_files(client, rid, files)
    repo = tmp / "repo"
    repo.mkdir()
    (repo / "model.pt").write_text("old version")
    ma.copy_back(client, rid, repo, names=["model.pt"])
    assert (repo / "model.pt.previous").read_text() == "old version"


def test_pytorch_model_logging_has_signature_and_reloads(setup):
    torch = pytest.importorskip("torch")
    import numpy as np
    import mlflow
    import mlflow.pytorch
    client, rid, _, _ = setup
    mlflow.set_tracking_uri(client.tracking_uri)
    net = torch.nn.Linear(4, 2)
    x = np.random.rand(2, 4).astype("float32")
    expected = net(torch.tensor(x)).detach().numpy()
    info = ma.log_pytorch_model(net, rid, x, expected)
    # MLflow 3 keeps the model as a "logged model", not inside the run's artifact list
    assert mlflow.models.get_model_info(info.model_uri).signature is not None
    loaded = mlflow.pytorch.load_model(info.model_uri)
    got = loaded(torch.tensor(x)).detach().numpy()
    assert np.allclose(got, expected, atol=1e-6)