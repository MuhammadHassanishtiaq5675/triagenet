"""Tests for src/validation.py (M8a). Only fake data, no files, no model.

Rule under test: NO upper hard limits. Only invalid input is rejected; values
outside the training range give a soft warning.
"""
import copy

import pytest

from src.validation import INPUT_COLUMNS, NUMERIC_FIELDS, validate_patient

GOOD = {
    "Sex": 2, "Age": 55, "Patients number per hour": 8, "Arrival mode": 3,
    "Injury": 1, "Mental": 1, "Pain": 1, "NRS_pain": 5, "SBP": 130, "DBP": 80,
    "HR": 90, "RR": 18, "BT": 36.8, "Saturation": 97,
}
RANGES = {"Age": {"min": 16, "max": 95}, "HR": [32, 148], "NRS_pain": {"min": 1, "max": 10},
          "Patients number per hour": {"min": 1, "max": 17}}


def make(**changes):
    p = copy.deepcopy(GOOD)
    p.update(changes)
    return p


def fields(res):
    return {e["field"] for e in res.errors}


def test_good_patient_is_ok():
    res = validate_patient(GOOD, RANGES)
    assert res.ok and not res.warnings and not res.out_of_range
    assert set(res.cleaned) == set(INPUT_COLUMNS)


def test_age_minimum_is_16():
    assert validate_patient(make(Age=16)).ok
    assert validate_patient(make(Age=17)).ok
    for bad in (15, 15.9, 0, -5):
        res = validate_patient(make(Age=bad))
        assert "Age" in fields(res)
        assert "at least 16" in res.errors[0]["message"]


@pytest.mark.parametrize("name", [n for n in NUMERIC_FIELDS if n != "Age"])
def test_negative_numbers_are_rejected(name):
    res = validate_patient(make(**{name: -1}))
    assert name in fields(res)
    assert "cannot be negative" in res.errors[0]["message"]


def test_zero_is_accepted_for_non_age_fields_with_soft_warning():
    res = validate_patient(make(HR=0), RANGES)
    assert res.ok and res.out_of_range and any("Heart rate" in w for w in res.warnings)


def test_no_upper_hard_limit_only_soft_warning():
    big = make(Age=120, HR=1000, **{"Patients number per hour": 40})
    res = validate_patient(big, RANGES)
    assert res.ok and res.out_of_range and len(res.warnings) == 3
    assert all("outside the training range" in w and "may be less reliable" in w
               for w in res.warnings)


def test_no_ranges_means_no_range_warning():
    res = validate_patient(make(Age=500, SBP=9999, HR=1e6))
    assert res.ok and res.warnings == []


def test_patients_per_hour_above_training_max_is_only_a_warning():
    col = "Patients number per hour"
    res = validate_patient(make(**{col: 18}), RANGES)
    assert res.ok and any("Patients per hour" in w for w in res.warnings)
    assert validate_patient(make(**{col: 17}), RANGES).warnings == []


@pytest.mark.parametrize("bad", ["abc", "", "  ", float("nan"), float("inf"), True, [1], {"a": 1}])
def test_text_empty_nan_inf_bool_rejected(bad):
    assert "HR" in fields(validate_patient(make(HR=bad)))


def test_numeric_text_is_accepted_and_cleaned():
    res = validate_patient(make(HR="90", BT="36,8"))
    assert res.ok and res.cleaned["HR"] == 90 and res.cleaned["BT"] == 36.8


def test_decimal_age_is_accepted():
    assert validate_patient(make(Age=40.5)).cleaned["Age"] == 40.5
    assert validate_patient(make(Age=40.0)).cleaned["Age"] == 40


@pytest.mark.parametrize("name,bad", [("Sex", 3), ("Injury", 0), ("Mental", 5),
                                      ("Arrival mode", 6), ("Pain", 2), ("Sex", "x"), ("Sex", 1.5)])
def test_unknown_category_code_rejected(name, bad):
    assert name in fields(validate_patient(make(**{name: bad})))


def test_missing_required_field_rejected():
    p = make()
    del p["HR"]
    assert "HR" in fields(validate_patient(p))
    assert "Sex" in fields(validate_patient(make(Sex=None)))


def test_pain_no_ignores_nrs_and_sets_missing():
    res = validate_patient(make(Pain=0, NRS_pain=7))
    assert res.ok and res.cleaned["NRS_pain"] is None
    assert validate_patient(make(Pain=0, NRS_pain="junk")).ok


def test_pain_yes_requires_valid_nrs():
    p = make(Pain=1)
    del p["NRS_pain"]
    assert "NRS_pain" in fields(validate_patient(p))
    assert "NRS_pain" in fields(validate_patient(make(Pain=1, NRS_pain=None)))
    assert "NRS_pain" in fields(validate_patient(make(Pain=1, NRS_pain=-2)))
    assert validate_patient(make(Pain=1, NRS_pain=40), RANGES).out_of_range   # warning only


def test_spo2_not_measured_is_allowed_only_as_explicit_null():
    res = validate_patient(make(Saturation=None))
    assert res.ok and res.cleaned["Saturation"] is None and not res.spo2_measured
    p = make()
    del p["Saturation"]
    assert "Saturation" in fields(validate_patient(p))


def test_spo2_below_50_is_treated_as_missing_with_warning():
    res = validate_patient(make(Saturation=30))
    assert res.ok and not res.spo2_measured
    assert any("treated as 'not measured'" in w for w in res.warnings)
    assert validate_patient(make(Saturation=50)).spo2_measured


def test_other_vitals_cannot_be_missing():
    assert "SBP" in fields(validate_patient(make(SBP=None)))


def test_soft_warning_outside_training_range():
    res = validate_patient(make(Age=99, HR=150), RANGES)
    assert res.ok and res.out_of_range and len(res.warnings) == 2
    assert any("Age" in w and "outside the training range" in w for w in res.warnings)
    assert any("Heart rate" in w for w in res.warnings)


def test_no_warning_inside_range():
    assert not validate_patient(make(Age=95, HR=32), RANGES).warnings


def test_unknown_fields_are_ignored():
    res = validate_patient(make(name="Ali", note="x"))
    assert res.ok and "name" not in res.cleaned and "note" not in res.cleaned


def test_body_must_be_object():
    for bad in (None, [], "x", 5):
        res = validate_patient(bad)
        assert not res.ok and res.errors[0]["field"] == "_body"


def test_error_messages_are_plain_text_without_traceback():
    res = validate_patient(make(HR=-5))
    text = res.errors[0]["message"]
    assert "Traceback" not in text and "Heart rate" in text and "-5" in text
