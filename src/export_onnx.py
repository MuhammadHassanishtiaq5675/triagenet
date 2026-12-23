"""One-time conversion: artifacts/model.pt -> artifacts/model.onnx (spec P8-3, Route A).

    python -m src.export_onnx            (needs:  pip install onnx onnxruntime)
    python -m src.export_onnx --force    (overwrite an existing model.onnx)

Why: a Vercel function cannot hold PyTorch (measured: torch alone 519 MB on Windows,
the Vercel limit is about 500 MB). The network is tiny, so we convert it to ONNX and
run it with the small onnxruntime. The sklearn preprocessor stays exactly the same.

After exporting, the script runs the SAME random inputs through PyTorch and through
ONNX and prints the largest difference. It must be below 1e-5, otherwise exit code 1.
model.pt itself is never changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
TOLERANCE = 1e-5


def _load_torch_model(directory: Path):
    import torch
    from src.model import MultiTaskNet
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    model = MultiTaskNet(**config)
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, config


def export_model(directory=ARTIFACTS, force: bool = True) -> Path:
    """Write <directory>/model.onnx from <directory>/model.pt. Returns the path."""
    import torch
    directory = Path(directory)
    out = directory / "model.onnx"
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists (use --force to overwrite)")
    model, config = _load_torch_model(directory)
    dummy = torch.zeros(1, config["n_features"], dtype=torch.float32)
    kwargs = dict(
        input_names=["x"], output_names=["logits", "stay_z"],
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}, "stay_z": {0: "batch"}},
        opset_version=17,
    )
    try:                                                   # classic exporter first
        torch.onnx.export(model, (dummy,), str(out), dynamo=False, **kwargs)
    except Exception as first_error:                       # newer / older torch versions
        print(f"classic exporter failed ({type(first_error).__name__}); trying the default one")
        torch.onnx.export(model, (dummy,), str(out))
    return out


def check_equal(directory=ARTIFACTS, n: int = 64, seed: int = 42) -> float:
    """Largest absolute difference between PyTorch and ONNX on n random inputs."""
    import onnxruntime as ort
    import torch
    directory = Path(directory)
    model, config = _load_torch_model(directory)
    x = np.random.default_rng(seed).normal(size=(n, config["n_features"])).astype(np.float32)
    with torch.no_grad():
        logits_t, stay_t = model(torch.from_numpy(x))
    sess = ort.InferenceSession(str(directory / "model.onnx"), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    outs = [sess.run(None, {name: x[i:i + 1]}) for i in range(n)]     # row by row: works for any export
    logits_o = np.concatenate([o[0] for o in outs])
    stay_o = np.concatenate([np.asarray(o[1]).reshape(-1) for o in outs])
    return float(max(np.abs(logits_o - logits_t.numpy()).max(),
                     np.abs(stay_o - stay_t.numpy().reshape(-1)).max()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Convert model.pt to model.onnx")
    parser.add_argument("--force", action="store_true", help="overwrite an existing model.onnx")
    args = parser.parse_args(argv)
    out = export_model(ARTIFACTS, force=args.force)
    diff = check_equal(ARTIFACTS)
    print(f"written: {out}  ({out.stat().st_size / 1024:.1f} KB)")
    print(f"largest difference torch vs onnx: {diff:.2e}  (limit {TOLERANCE:.0e})")
    if diff >= TOLERANCE:
        print("FAIL: outputs differ too much; do not use this model.onnx")
        return 1
    print("OK: model.onnx gives the same numbers as model.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
