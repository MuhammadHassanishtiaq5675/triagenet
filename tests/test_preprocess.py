"""tests/test_preprocess.py - M2 preprocessing tests."""
import json

import joblib
import numpy as np
import pytest

from src import preprocess as sp
from src.data import ROOT, add_targets, clean_structural, load_config, load_raw

cfg = load_config()
SAT = cfg["cleaning"]["saturation_min_valid"]
PATIENT = {"Sex": 2, "Age": 60, "Patients number per hour": 7, "Arrival mode": 3,
           "Injury": 1, "Mental": 1, "Pain": 1, "NRS_pain": 4, "SBP": 130,
           "DBP": 80, "HR": 82, "RR": 20, "BT": 36.5, "Saturation": 98}


@pytest.fixture(scope="module")
def pool():
    raw = load_raw(ROOT / cfg["paths"]["raw_csv"], cfg["paths"]["csv_sep"])
    df = add_targets(clean_structural(raw, cfg), cfg)
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        idx = json.load(f)
    return df.iloc[idx["pool_idx"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted(pool):
    return sp.fit_all(pool, SAT)


def test_shape_names_and_no_nan(pool, fitted):
    pre, _ = fitted
    X = sp.transform(pre, pool)
    assert X.shape == (len(pool), 20)
    assert X.dtype == np.float32
    assert np.isfinite(X).all()
    assert len(pre.named_steps["ct"].get_feature_names_out()) == 20


def test_raw_dict_to_vector(fitted):
    pre, _ = fitted
    X = sp.transform(pre, sp.to_dataframe(PATIENT))
    assert X.shape == (1, 20) and np.isfinite(X).all()
    assert np.array_equal(X, sp.transform(pre, sp.to_dataframe(dict(PATIENT))))


def test_fit_uses_only_given_rows(pool):
    small = pool.iloc[:100]
    pre, _ = sp.fit_all(small, SAT)
    stats = pre.named_steps["ct"].named_transformers_["num"].named_steps["imp"].statistics_
    expected = sp._prepare(small, SAT)[sp.NUMERIC_COLS].median().to_numpy()
    assert np.allclose(stats, expected)


def test_arrival_codes_6_and_7_merge_to_other(fitted):
    pre, _ = fitted
    a = sp.transform(pre, sp.to_dataframe({**PATIENT, "Arrival mode": 5}))
    for code in (6, 7):
        b = sp.transform(pre, sp.to_dataframe({**PATIENT, "Arrival mode": code}))
        assert np.array_equal(a, b)


def test_missing_indicators(fitted):
    pre, _ = fitted
    names = list(pre.named_steps["ct"].get_feature_names_out())
    i_nrs, i_sat = names.index("miss__missingindicator_NRS_pain"), names.index("miss__missingindicator_Saturation")
    full = sp.transform(pre, sp.to_dataframe(PATIENT))
    empty = sp.transform(pre, sp.to_dataframe({**PATIENT, "NRS_pain": None, "Saturation": None}))
    assert full[0, i_nrs] == 0 and full[0, i_sat] == 0
    assert empty[0, i_nrs] == 1 and empty[0, i_sat] == 1


def test_saturation_rule_applied_to_app_input(fitted):
    pre, _ = fitted
    low = sp.transform(pre, sp.to_dataframe({**PATIENT, "Saturation": 20}))
    none = sp.transform(pre, sp.to_dataframe({**PATIENT, "Saturation": None}))
    assert np.array_equal(low, none)


def test_unknown_category_is_rejected(fitted):
    pre, _ = fitted
    with pytest.raises(ValueError):
        sp.transform(pre, sp.to_dataframe({**PATIENT, "Sex": 3}))


def test_save_and_reload_gives_same_output(fitted, tmp_path):
    pre, _ = fitted
    path = tmp_path / "pre.joblib"
    joblib.dump(pre, path)
    df = sp.to_dataframe(PATIENT)
    assert np.array_equal(sp.transform(pre, df), sp.transform(joblib.load(path), df))


def test_stay_transform_roundtrip_and_nan():
    st = sp.StayTransform().fit([10, 100, 1000, np.nan])
    z = st.transform(np.array([10.0, 100.0, 1000.0, np.nan]))
    assert np.isnan(z[3])
    assert np.allclose(st.inverse(z[:3]), [10, 100, 1000])
    assert st.inverse(np.array([-1000.0]))[0] == 0.0


def test_stay_transform_fit_ignores_nan_rows(pool):
    st = sp.StayTransform().fit(pool[sp.STAY_COL])
    valid = np.log1p(pool[sp.STAY_COL].dropna().to_numpy(dtype=float))
    assert abs(st.mean - valid.mean()) < 1e-9
    assert st.n_valid == len(valid)


def test_schema_contents(pool, fitted):
    pre, st = fitted
    schema = sp.build_schema(pool, pre, st, SAT, cfg["seed"], cfg["cleaning"]["stay_max_valid_min"])
    assert schema["n_features"] == 20
    assert schema["input_columns"] == sp.INPUT_COLUMNS
    assert set(schema["numeric_ranges_seen_in_training"]) == set(sp.NUMERIC_COLS)
    assert schema["n_train_rows"] == len(pool)
    json.dumps(schema)