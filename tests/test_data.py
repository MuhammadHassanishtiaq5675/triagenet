"""tests/test_data.py - M1 data tests."""
import json

from src.data import (ROOT, TRIAGE_MAP, add_targets, clean_structural,
                      file_sha256, load_config, load_raw)

cfg = load_config()


def _df():
    raw = load_raw(ROOT / cfg["paths"]["raw_csv"], cfg["paths"]["csv_sep"])
    return add_targets(clean_structural(raw, cfg), cfg)


def _split():
    with open(ROOT / cfg["paths"]["split_indices"], encoding="utf-8") as f:
        return json.load(f)


def test_no_leakage_columns():
    df = _df()
    for c in cfg["columns"]["leakage"] + cfg["columns"]["excluded_v1"]:
        assert c not in df.columns


def test_label_mapping():
    assert TRIAGE_MAP == {1: 2, 2: 2, 3: 1, 4: 0, 5: 0}


def test_targets_valid():
    df = _df()
    assert set(df["triage_level"].unique()) == {0, 1, 2}


def test_stay_rule_cl01():
    """Stays above the fixed limit must be NaN; nothing above the limit remains."""
    df = _df()
    limit = cfg["cleaning"]["stay_max_valid_min"]
    stay = df["Length of stay_min"]
    assert stay.isna().sum() > 0
    assert (stay.dropna() <= limit).all()
    assert (stay.dropna() >= 0).all()


def test_split_no_overlap_and_complete():
    s = _split()
    pool, test = set(s["pool_idx"]), set(s["test_idx"])
    assert pool.isdisjoint(test)
    assert len(pool) + len(test) == s["n_rows"] == 1267


def test_split_is_stratified():
    df, s = _df(), _split()
    overall = df["triage_level"].value_counts(normalize=True)
    test = df.iloc[s["test_idx"]]["triage_level"].value_counts(normalize=True)
    for k in overall.index:
        assert abs(overall[k] - test[k]) < 0.02


def test_split_matches_raw_csv_checksum():
    assert _split()["csv_sha256"] == file_sha256(ROOT / cfg["paths"]["raw_csv"])

def test_saturation_rule_cl03():
    """No saturation value below the fixed limit may remain."""
    df = _df()
    low = cfg["cleaning"]["saturation_min_valid"]
    assert (df["Saturation"].dropna() >= low).all()