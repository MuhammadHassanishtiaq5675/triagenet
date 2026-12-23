import json
import random

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

from src.search_space import PARAM_NAMES
from src.study_utils import select_best
from src.tuning_report import (plot_history, plot_importances, plot_parallel, write_best_params,
                               write_results)

optuna.logging.set_verbosity(optuna.logging.WARNING)
DIST = {"lr": FloatDistribution(1e-4, 1e-2, log=True),
        "weight_decay": FloatDistribution(1e-6, 1e-2, log=True),
        "hidden_dim": CategoricalDistribution([32, 64, 128, 256]),
        "n_layers": IntDistribution(1, 3), "dropout": FloatDistribution(0.0, 0.5),
        "batch_size": CategoricalDistribution([16, 32, 64]),
        "lambda_stay": FloatDistribution(0.05, 5.0, log=True),
        "class_weight_power": FloatDistribution(0.0, 1.0)}


def fake_study(n=8):
    rng = random.Random(0)
    study = optuna.create_study(direction="maximize")
    for i in range(n):
        params = {"lr": 10 ** rng.uniform(-4, -2), "weight_decay": 10 ** rng.uniform(-6, -2),
                  "hidden_dim": rng.choice([32, 64, 128, 256]), "n_layers": rng.randint(1, 3),
                  "dropout": rng.uniform(0, 0.5), "batch_size": rng.choice([16, 32, 64]),
                  "lambda_stay": 10 ** rng.uniform(-1.3, 0.7), "class_weight_power": rng.random()}
        value = 0.55 + 0.01 * i
        summary = {"cv_macro_f1": value, "cv_macro_f1_std": 0.03, "cv_critical_recall": 0.5,
                   "cv_triage_accuracy": 0.64, "cv_stay_mae_min": 1430.0,
                   "cv_critical_missed_as_normal_total": 33.0}
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=DIST, value=value,
            user_attrs={"summary": summary, "epochs": 20 + i, "mlflow_run_id": f"run{i:04d}abcd"}))
    return study


def test_best_params_json_has_all_keys(tmp_path):
    study = fake_study()
    best = select_best(study)
    path = write_best_params(best, "unit", 42, tmp_path / "tuning" / "best_params.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in PARAM_NAMES + ["epochs", "cv_macro_f1", "study_name", "trial_number", "seed"]:
        assert key in data
    assert data["trial_number"] == best.number and data["epochs"] == best.user_attrs["epochs"]


def test_history_plot_written(tmp_path):
    out = plot_history(fake_study(), tmp_path / "h.png")
    assert out.exists() and out.stat().st_size > 0


def test_parallel_plot_written(tmp_path):
    out = plot_parallel(fake_study(), tmp_path / "p.png")
    assert out.exists() and out.stat().st_size > 0


def test_importance_plot_written_or_skipped_cleanly(tmp_path):
    out = plot_importances(fake_study(), tmp_path / "i.png")
    assert out is None or out.exists()           # None = optuna could not compute it (handled)


def test_results_files_written(tmp_path):
    study = fake_study()
    info = write_results(study, select_best(study), "parent123", 12.0, 42, tmp_path)
    text = info["md"].read_text(encoding="utf-8")
    assert "parent123" in text and "Default vs tuned" in text
    assert len(info["csv"].read_text(encoding="utf-8").strip().splitlines()) == 9   # header + 8 trials