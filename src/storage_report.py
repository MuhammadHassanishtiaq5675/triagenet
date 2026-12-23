"""M6: size check of the MLflow / Optuna files and portability check of artifact paths (P6-5).

Why: master 11.4 says commit mlflow.db + mlartifacts/ ONLY if the total is small (< ~50 MB).
We also check if mlflow.db stores machine-specific absolute paths such as C:/dev/...
(those would not work on another laptop and would leak a personal path into a public repo).

Run:  python -m src.storage_report
Read-only: it opens mlflow.db in read-only mode and changes nothing.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIMIT_MB = 50.0  # master 11.4
ABS_PATTERN = re.compile(r"^(?:[A-Za-z]:[\\/]|/|file:|\\\\)")


def folder_size_bytes(path: Path) -> int:
    """Total size of a file or of all files below a folder (0 if missing)."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def is_absolute_location(value: str | None) -> bool:
    """True for paths tied to one machine (C:/..., /home/..., file:///...)."""
    if not value:
        return False
    return bool(ABS_PATTERN.match(value.strip()))


def read_locations(db_path: Path) -> dict:
    """Read artifact locations from mlflow.db (read-only)."""
    out = {"experiments": [], "runs": []}
    if not db_path.exists():
        return out
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        out["experiments"] = [r[0] for r in con.execute("SELECT artifact_location FROM experiments")]
        out["runs"] = [r[0] for r in con.execute("SELECT artifact_uri FROM runs")]
    finally:
        con.close()
    return out


def build_report(root: Path) -> dict:
    sizes = {name: folder_size_bytes(root / name) for name in ("mlflow.db", "mlartifacts", "optuna.db")}
    total_mb = sum(sizes.values()) / 1024 / 1024
    loc = read_locations(root / "mlflow.db")
    n_abs_exp = sum(is_absolute_location(x) for x in loc["experiments"])
    n_abs_run = sum(is_absolute_location(x) for x in loc["runs"])
    n_all = len(loc["experiments"]) + len(loc["runs"])
    portable = n_all > 0 and (n_abs_exp + n_abs_run) == 0
    small = total_mb < LIMIT_MB
    if small and portable:
        advice = "Size is small AND paths are portable: committing mlflow.db + mlartifacts/ is allowed (user decides)."
    elif small and not portable:
        advice = ("Size is small BUT stored artifact paths are machine-specific (absolute): do NOT commit mlflow.db; "
                  "commit docs/ screenshots + exported tables only (proposal P6-5).")
    else:
        advice = "Total is above the limit: commit screenshots only (master 11.4)."
    example = next((x for x in loc["experiments"] + loc["runs"] if is_absolute_location(x)), None)
    return {"sizes_bytes": sizes, "total_mb": total_mb, "limit_mb": LIMIT_MB,
            "n_locations": n_all, "n_absolute": n_abs_exp + n_abs_run,
            "example_absolute": example, "portable": portable, "advice": advice}


def to_markdown(rep: dict) -> str:
    rows = "\n".join(f"| {k} | {v / 1024 / 1024:.3f} |" for k, v in rep["sizes_bytes"].items())
    ex = rep["example_absolute"] or "-"
    return (f"# Storage report (MLflow / Optuna)\n\n| file / folder | size MB |\n|---|---|\n{rows}\n"
            f"| **total** | **{rep['total_mb']:.3f}** |\n\n- Limit from master 11.4: {rep['limit_mb']} MB\n"
            f"- Artifact locations stored in mlflow.db: {rep['n_locations']}, of which absolute (machine-specific): {rep['n_absolute']}\n"
            f"- Example absolute path (local only, do not publish): `{ex}`\n- Portable: {rep['portable']}\n\n"
            f"**Advice:** {rep['advice']}\n\nThe final decision is made by the user.\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--write", action="store_true", help="also write docs/storage_report.md")
    args = ap.parse_args()
    rep = build_report(Path(args.root))
    text = to_markdown(rep)
    print(text)
    if args.write:
        out = Path(args.root) / "docs" / "storage_report.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        # the example path is personal, so the committed file hides it
        out.write_text(text.replace(f"`{rep['example_absolute']}`", "`(hidden)`") if rep["example_absolute"] else text,
                       encoding="utf-8")
        print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())