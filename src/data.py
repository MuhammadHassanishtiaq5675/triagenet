"""src/data.py - Part 1: load raw CSV, structural cleaning, targets, split.

Structural cleaning means: turn junk text into NaN and drop forbidden columns.
It never looks at labels. Outlier caps and imputation come later (M2),
and only from the pool (decision S-01).
"""
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

# Master Section 6.1: KTAS 1-2 = Critical(2), 3 = Urgent(1), 4-5 = Normal(0)
TRIAGE_MAP = {1: 2, 2: 2, 3: 1, 4: 0, 5: 0}


def load_config(path=None):
    """Read configs/default.yaml."""
    path = path or ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_sha256(path):
    """Checksum of a file, to prove which raw data a split was made from."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_raw(csv_path, sep):
    """Read the raw CSV (never edited). Try utf-8 first, then latin-1."""
    try:
        df = pd.read_csv(csv_path, sep=sep, encoding="utf-8")
        used = "utf-8"
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, sep=sep, encoding="latin-1")
        used = "latin-1"
    df.columns = df.columns.str.strip()
    logger.info("Loaded %s with sep %r and encoding %s, shape %s", csv_path, sep, used, df.shape)
    if df.shape != (1267, 24):
        raise ValueError(f"Unexpected shape {df.shape}, expected (1267, 24)")
    return df
def clean_structural(df, cfg):
    """Junk text -> NaN, rules CL-01 and CL-03, drop forbidden columns."""
    df = df.copy()
    cols = cfg["columns"]
    rules = cfg["cleaning"]
    for c in cols["numeric_inputs"] + [cols["target_stay"]]:
        converted = pd.to_numeric(df[c], errors="coerce")
        newly_nan = int((df[c].notna() & converted.isna()).sum())
        logger.info("%s: %d junk values turned into NaN", c, newly_nan)
        df[c] = converted

    # CL-01: a stay above the limit is impossible (about 485 days). The row stays
    # (triage labels are still valid); only the stay value becomes NaN.
    stay = cols["target_stay"]
    too_long = df[stay] > rules["stay_max_valid_min"]
    logger.info("%s: %d values above %d set to NaN (CL-01)",
                stay, int(too_long.sum()), rules["stay_max_valid_min"])
    df.loc[too_long, stay] = float("nan")

    # CL-03: oxygen saturation below the limit is physiologically implausible
    # (a likely typing error). Only the value becomes NaN; the row stays.
    too_low = df["Saturation"] < rules["saturation_min_valid"]
    logger.info("Saturation: %d values below %d set to NaN (CL-03)",
                int(too_low.sum()), rules["saturation_min_valid"])
    df.loc[too_low, "Saturation"] = float("nan")

    df = df.drop(columns=cols["leakage"] + cols["excluded_v1"])
    return df

def add_targets(df, cfg):
    """Add triage_level (0/1/2) from KTAS_expert. Stay stays raw for now."""
    ktas = pd.to_numeric(df[cfg["columns"]["target_expert"]], errors="coerce")
    if ktas.isna().any() or not ktas.isin(list(TRIAGE_MAP)).all():
        raise ValueError("KTAS_expert has missing or unexpected values")
    df = df.copy()
    df["triage_level"] = ktas.astype(int).map(TRIAGE_MAP)
    return df


def make_split(df, seed, test_size):
    """Stratified 80/20 split. Returns sorted row positions (pool, test)."""
    positions = list(range(len(df)))
    pool, test = train_test_split(
        positions, test_size=test_size, stratify=df["triage_level"], random_state=seed
    )
    return sorted(pool), sorted(test)


def save_split(df, pool, test, cfg):
    """Write split_indices.json. Refuses to overwrite (decision rule)."""
    out = ROOT / cfg["paths"]["split_indices"]
    if out.exists():
        raise FileExistsError(f"{out} already exists. Do not regenerate without approval.")
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "seed": cfg["seed"],
        "test_size": cfg["split"]["test_size"],
        "n_rows": len(df),
        "csv_sha256": file_sha256(ROOT / cfg["paths"]["raw_csv"]),
        "pool_class_counts": df.iloc[pool]["triage_level"].value_counts().sort_index().to_dict(),
        "test_class_counts": df.iloc[test]["triage_level"].value_counts().sort_index().to_dict(),
        "pool_idx": pool,
        "test_idx": test,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(info, f)
    logger.info("Saved %s (pool %d, test %d)", out, len(pool), len(test))
    return info


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    raw = load_raw(ROOT / cfg["paths"]["raw_csv"], cfg["paths"]["csv_sep"])
    df = add_targets(clean_structural(raw, cfg), cfg)
    pool, test = make_split(df, cfg["seed"], cfg["split"]["test_size"])
    info = save_split(df, pool, test, cfg)
    print("pool:", len(pool), info["pool_class_counts"])
    print("test:", len(test), info["test_class_counts"])
    print("overlap:", len(set(pool) & set(test)))
    print("sha256:", info["csv_sha256"])


if __name__ == "__main__":
    sys.exit(main())