"""READ-ONLY size estimate of the web-app function bundle (module M8a, spec P8-3).

    python -m src.measure_bundle
    python -m src.measure_bundle --onnx

Why: Vercel limits the size of a Python function (docs: about 500 MB uncompressed,
re-check in M9). PyTorch is big, so we MEASURE before choosing
Route B (PyTorch CPU) or Route A (ONNX + onnxruntime).

How: it takes the packages the app really imports (torch, numpy, pandas,
scikit-learn, scipy, joblib — or ONNX_PACKAGES with --onnx), follows their
dependencies, and adds up the file sizes of what is installed in YOUR .venv,
plus artifacts/, src/ and api/.

HONEST LIMIT: this is a WINDOWS estimate (DLL files). The real size is the Linux
build on Vercel (M9: read it from the Vercel build log). Nothing is written or changed.
"""
from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PACKAGES = ["torch", "numpy", "pandas", "scikit-learn", "scipy", "joblib"]
ONNX_PACKAGES = ["onnxruntime", "numpy", "pandas", "scikit-learn", "scipy", "joblib"]
LIMIT_MB = 500          # Vercel docs figure (uncompressed); verify again in M9
MB = 1024 * 1024


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _req_name(requirement: str):
    """'numpy>=1.2 ; python_version>"3"' -> 'numpy'. Optional extras are skipped."""
    if "extra ==" in requirement or "extra==" in requirement:
        return None
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return _norm(m.group(1)) if m else None


def closure(roots) -> dict:
    """roots -> {normalised name: Distribution or None (not installed)}."""
    seen, stack = {}, [_norm(r) for r in roots]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            seen[name] = None
            continue
        seen[name] = dist
        for req in dist.requires or []:
            dep = _req_name(req)
            if dep and dep not in seen:
                stack.append(dep)
    return seen


def dist_size(dist) -> int:
    total = 0
    for f in dist.files or []:
        try:
            p = Path(dist.locate_file(f))
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def folder_size(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    packages = closure(ONNX_PACKAGES if "--onnx" in args else APP_PACKAGES)
    rows = [(n, d.version, dist_size(d)) for n, d in packages.items() if d is not None]
    missing = sorted(n for n, d in packages.items() if d is None)
    rows.sort(key=lambda r: r[2], reverse=True)

    print(f"{'package':32} {'version':14} {'MB':>9}")
    for name, version, size in rows[:15]:
        print(f"{name:32} {version:14} {size / MB:9.1f}")
    if len(rows) > 15:
        print(f"... and {len(rows) - 15} smaller packages")
    py_total = sum(r[2] for r in rows)

    extra = {
        "artifacts/ (model files)": folder_size(ROOT / "artifacts"),
        "src/ + api/ (our code)": folder_size(ROOT / "src") + folder_size(ROOT / "api"),
    }
    print()
    print(f"{'Python packages (estimate)':32} {'':14} {py_total / MB:9.1f}")
    for label, size in extra.items():
        print(f"{label:32} {'':14} {size / MB:9.1f}")
    total = py_total + sum(extra.values())
    print(f"{'TOTAL (Windows estimate)':32} {'':14} {total / MB:9.1f}")
    print(f"\nVercel limit in the docs: about {LIMIT_MB} MB uncompressed (re-check in M9).")
    print("This is a Windows estimate. The real Linux size comes from the Vercel build log (M9).")
    print("public/ (the website) is served as static files and is not counted here.")
    if missing:
        print("Not installed (marker-only or optional dependencies, ignored):", ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
