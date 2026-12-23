"""Tests for src/measure_bundle.py (M8a). The script must be read-only."""
from src import measure_bundle as mb


def test_name_helpers():
    assert mb._norm("Scikit_Learn") == "scikit-learn"
    assert mb._req_name("numpy>=1.2") == "numpy"
    assert mb._req_name('numpy>=1.2 ; python_version > "3"') == "numpy"
    assert mb._req_name('pytest ; extra == "dev"') is None


def test_closure_and_size_for_an_installed_package():
    found = mb.closure(["pytest"])
    assert found["pytest"] is not None
    assert mb.dist_size(found["pytest"]) > 0


def test_unknown_package_is_reported_not_crashing():
    assert mb.closure(["no-such-package-xyz"])["no-such-package-xyz"] is None


def test_main_prints_total_and_writes_nothing(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert mb.main([]) == 0
    out = capsys.readouterr().out
    assert "TOTAL" in out and "Windows estimate" in out
    assert list(tmp_path.iterdir()) == []
