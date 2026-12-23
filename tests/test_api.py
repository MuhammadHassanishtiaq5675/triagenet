"""Tests for src/api_core.py (M8a). Uses the real model files; nothing is stored."""
import json
import logging

import pytest

from src import api_core

GOOD = {
    "Sex": 2, "Age": 55, "Patients number per hour": 8, "Arrival mode": 3,
    "Injury": 1, "Mental": 1, "Pain": 1, "NRS_pain": 5, "SBP": 130, "DBP": 80,
    "HR": 90, "RR": 18, "BT": 36.8, "Saturation": 97,
}


def post(payload):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return api_core.handle_predict("POST", body)


def test_valid_request_gives_200_with_expected_keys():
    status, out = post(GOOD)
    assert status == 200
    assert {"triage_label", "probabilities", "stay_minutes", "warnings"} <= set(out)


def test_numeric_strings_from_the_form_work():
    form = dict(GOOD, Age="55", SBP="130", BT="36.8")
    assert post(form)[0] == 200


def test_invalid_values_give_400_with_field_errors_and_no_traceback():
    status, out = post(dict(GOOD, HR=-3, Age=""))
    assert status == 400
    assert {e["field"] for e in out["errors"]} == {"HR", "Age"}
    assert "Traceback" not in json.dumps(out)


def test_empty_form_values_are_rejected_not_turned_into_zero():
    status, out = post(dict(GOOD, SBP=""))
    assert status == 400 and out["errors"][0]["field"] == "SBP"


def test_bad_json_and_wrong_body_type():
    assert post(b"{not json")[0] == 400
    assert post(b"\xff\xfe")[0] == 400
    assert post(b"[1,2,3]")[0] == 400


def test_oversized_body_is_rejected():
    assert api_core.handle_predict("POST", b"x" * (api_core.MAX_BODY_BYTES + 1))[0] == 413


def test_wrong_methods_are_rejected():
    assert api_core.handle_predict("GET", b"")[0] == 405
    assert api_core.handle_info("POST")[0] == 405
    assert api_core.handle_health("POST")[0] == 405


def test_values_outside_training_range_are_not_blocked():
    status, out = post(dict(GOOD, Age=120))
    assert status == 200 and out["out_of_range"] is True


def test_info_and_health_work():
    s1, info = api_core.handle_info("GET")
    s2, health = api_core.handle_health("GET")
    assert s1 == 200 and "metrics" in info and "disclaimer" in info
    assert s2 == 200 and health["status"] == "ok"


def test_unexpected_crash_gives_generic_500_and_logs_no_patient_values(monkeypatch, caplog):
    def boom(_):
        raise RuntimeError("secret patient value 7654321")
    monkeypatch.setattr(api_core.inference, "predict", boom)
    with caplog.at_level(logging.DEBUG):
        status, out = post(dict(GOOD, Age=7654321))
    assert status == 500
    assert "7654321" not in json.dumps(out) and "Traceback" not in json.dumps(out)
    assert "7654321" not in caplog.text and "secret" not in caplog.text
