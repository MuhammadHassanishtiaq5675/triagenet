"""src/preprocess.py - M2: the ONE preprocessing pipeline.

Used by training, evaluation and the web app. Everything is fitted on the rows
it is given (a train fold or the full pool), never on the test set.
Importing this module must stay light: it does not import src.data at the top.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

INPUT_COLUMNS = ["Sex", "Age", "Patients number per hour", "Arrival mode", "Injury",
                 "Mental", "Pain", "NRS_pain", "SBP", "DBP", "HR", "RR", "BT", "Saturation"]
NUMERIC_COLS = ["Age", "Patients number per hour", "NRS_pain", "SBP", "DBP",
                "HR", "RR", "BT", "Saturation"]
MISSING_INDICATOR_COLS = ["NRS_pain", "Saturation"]   # P2-1
BINARY_COLS = ["Sex", "Injury"]                        # codes 1/2 -> one 0/1 column
ARRIVAL_COL = "Arrival mode"                           # codes 1-5 (6 and 7 become 5)
PASS_COLS = ["Mental", "Pain"]                         # Mental stays ordinal 1-4
STAY_COL = "Length of stay_min"


def _prepare(df, saturation_min_valid=50):
    """Raw table -> the 14 input columns with the same rules as src/data.py.

    Keeps only input columns (targets/leakage can never leak in), turns junk text
    into NaN, applies CL-03 (implausible Saturation -> NaN) and merges Arrival 6,7 -> 5.
    """
    df = df[INPUT_COLUMNS].copy()
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["Saturation"] < saturation_min_valid, "Saturation"] = np.nan
    df[ARRIVAL_COL] = df[ARRIVAL_COL].replace({6: 5, 7: 5})
    return df


def build_preprocessor(saturation_min_valid=50):
    """Create the (unfitted) pipeline: _prepare -> ColumnTransformer (20 features)."""
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    ct = ColumnTransformer(
        transformers=[
            ("num", num, NUMERIC_COLS),
            ("miss", MissingIndicator(features="all"), MISSING_INDICATOR_COLS),
            ("bin", OneHotEncoder(categories=[[1, 2], [1, 2]], drop="if_binary",
                                  sparse_output=False), BINARY_COLS),
            ("arrival", OneHotEncoder(categories=[[1, 2, 3, 4, 5]],
                                      sparse_output=False), [ARRIVAL_COL]),
            ("pass", "passthrough", PASS_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline([
        ("prep", FunctionTransformer(_prepare, kw_args={"saturation_min_valid": saturation_min_valid})),
        ("ct", ct),
    ])


def to_dataframe(patients):
    """One patient dict (or a list of dicts) -> DataFrame with the 14 input columns.

    NRS_pain and Saturation may be left out or None; all other keys are required.
    """
    if isinstance(patients, dict):
        patients = [patients]
    df = pd.DataFrame(patients)
    for c in MISSING_INDICATOR_COLS:
        if c not in df.columns:
            df[c] = np.nan
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    return df[INPUT_COLUMNS]


def transform(pre, df):
    """Fitted preprocessor + table -> float32 matrix, ready for PyTorch."""
    return np.asarray(pre.transform(df), dtype=np.float32)


class StayTransform:
    """stay minutes -> log1p -> z-score (mean/std from valid TRAIN stays only).

    NaN stays (rule CL-01) stay NaN; the stay loss ignores them later.
    """

    def __init__(self, mean=None, std=None, n_valid=None):
        self.mean, self.std, self.n_valid = mean, std, n_valid

    def fit(self, minutes):
        logs = np.log1p(np.asarray(minutes, dtype=float))
        logs = logs[~np.isnan(logs)]
        self.mean, self.std, self.n_valid = float(logs.mean()), float(logs.std()), int(len(logs))
        return self

    def transform(self, minutes):
        return (np.log1p(np.asarray(minutes, dtype=float)) - self.mean) / self.std

    def inverse(self, z):
        """z-score -> minutes (expm1), never negative."""
        minutes = np.expm1(np.asarray(z, dtype=float) * self.std + self.mean)
        return np.clip(minutes, 0, None)

    def to_dict(self):
        return {"mean_log1p": self.mean, "std_log1p": self.std, "n_valid_stays": self.n_valid}


def fit_all(pool, saturation_min_valid=50):
    """Fit preprocessor and stay transform on the GIVEN rows only."""
    pre = build_preprocessor(saturation_min_valid)
    pre.fit(pool)
    stay_tf = StayTransform().fit(pool[STAY_COL])
    return pre, stay_tf


def build_schema(pool, pre, stay_tf, saturation_min_valid, seed, stay_max_valid_min):
    """Everything the web app needs to know, as a JSON-serialisable dict."""
    prepared = _prepare(pool, saturation_min_valid)
    ranges = {c: {"min": float(prepared[c].min()), "max": float(prepared[c].max())}
              for c in NUMERIC_COLS}
    names = [str(n) for n in pre.named_steps["ct"].get_feature_names_out()]
    return {
        "input_columns": INPUT_COLUMNS,
        "optional_fields": MISSING_INDICATOR_COLS,
        "categorical_levels": {"Sex": [1, 2], "Injury": [1, 2], "Arrival mode": [1, 2, 3, 4, 5],
                               "Mental": [1, 2, 3, 4], "Pain": [0, 1]},
        "arrival_merge": "codes 6 and 7 are mapped to 5 (Other)",
        "saturation_min_valid": saturation_min_valid,
        "numeric_ranges_seen_in_training": ranges,
        "feature_names": names,
        "n_features": len(names),
        "stay": {**stay_tf.to_dict(), "max_valid_min": stay_max_valid_min},
        "n_train_rows": int(len(pool)),
        "seed": seed,
    }


def load_pool(cfg):
    """Cleaned POOL rows only (80 %). Test rows are never returned."""
    from src.data import add_targets, clean_structural, load_raw
    raw = load_raw(ROOT / cfg["paths"]["raw_csv"], cfg["paths"]["csv_sep"])
    df = add_targets(clean_structural(raw, cfg), cfg)
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        idx = json.load(f)
    return df.iloc[idx["pool_idx"]].reset_index(drop=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Re-import under the real module name, so joblib stores `src.preprocess._prepare`
    # and not `__main__._prepare` (the web app could not load the latter).
    import src.preprocess as sp
    from src.data import load_config

    cfg = load_config()
    sat = cfg["cleaning"]["saturation_min_valid"]
    pool = sp.load_pool(cfg)
    pre, stay_tf = sp.fit_all(pool, sat)
    X = sp.transform(pre, pool)

    out = sp.ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    joblib.dump(pre, out / "preprocessor.joblib")
    schema = sp.build_schema(pool, pre, stay_tf, sat, cfg["seed"],
                             cfg["cleaning"]["stay_max_valid_min"])
    with open(out / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    same = np.array_equal(sp.transform(joblib.load(out / "preprocessor.joblib"), pool), X)
    print("pool rows used:", len(pool))
    print("X shape:", X.shape, "| NaN in X:", int(np.isnan(X).sum()))
    print("features:", schema["feature_names"])
    print("stay log1p mean/std:", round(stay_tf.mean, 4), round(stay_tf.std, 4),
          "| valid stays:", stay_tf.n_valid)
    print("reload gives same output:", same)


if __name__ == "__main__":
    main()