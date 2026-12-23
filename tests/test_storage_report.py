"""Tests for src/storage_report.py — temp folders only."""
import sqlite3

import pytest

from src import storage_report as sr


@pytest.mark.parametrize("value,expected", [
    ("C:/dev/triagenet/mlartifacts/1", True), ("C:\\dev\\x", True), ("/home/u/x", True),
    ("file:///tmp/x", True), ("./mlartifacts/1", False), ("mlartifacts/1", False), (None, False)])
def test_is_absolute_location(value, expected):
    assert sr.is_absolute_location(value) is expected


def make_db(path, exp_loc, run_loc):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE experiments (artifact_location TEXT)")
    con.execute("CREATE TABLE runs (artifact_uri TEXT)")
    con.execute("INSERT INTO experiments VALUES (?)", (exp_loc,))
    con.execute("INSERT INTO runs VALUES (?)", (run_loc,))
    con.commit()
    con.close()


def test_sizes_and_absolute_detection(tmp_path):
    make_db(tmp_path / "mlflow.db", "C:/dev/a", "C:/dev/a/run")
    (tmp_path / "mlartifacts").mkdir()
    (tmp_path / "mlartifacts" / "f.bin").write_bytes(b"x" * 1000)
    (tmp_path / "optuna.db").write_bytes(b"y" * 500)
    rep = sr.build_report(tmp_path)
    assert rep["sizes_bytes"]["mlartifacts"] == 1000 and rep["sizes_bytes"]["optuna.db"] == 500
    assert rep["n_absolute"] == 2 and rep["portable"] is False
    assert "do NOT commit mlflow.db" in rep["advice"]


def test_portable_small_store(tmp_path):
    make_db(tmp_path / "mlflow.db", "./mlartifacts/1", "./mlartifacts/1/run")
    rep = sr.build_report(tmp_path)
    assert rep["portable"] is True and "allowed" in rep["advice"]


def test_missing_files_do_not_crash(tmp_path):
    rep = sr.build_report(tmp_path)
    assert rep["total_mb"] == 0 and rep["portable"] is False


def test_db_is_not_modified(tmp_path):
    make_db(tmp_path / "mlflow.db", "C:/x", "C:/x/r")
    before = (tmp_path / "mlflow.db").read_bytes()
    sr.build_report(tmp_path)
    assert (tmp_path / "mlflow.db").read_bytes() == before