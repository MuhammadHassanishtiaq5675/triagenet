"""src/baselines.py - the 6 simple baselines of master Section 9.2.

Fixed default settings, NOT tuned (decision P3-2). A neural network must beat
these to be worth using. Triage models predict class ids 0/1/2; stay models
predict the standardised log-stay (z-score), like the network will.
"""
import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

TRIAGE_NAMES = ["majority", "logreg", "rf"]
STAY_NAMES = ["median_stay", "ridge", "gb_reg"]

# Written to MLflow as run parameters
MODEL_PARAMS = {
    "majority": {"estimator": "DummyClassifier", "strategy": "most_frequent"},
    "logreg": {"estimator": "LogisticRegression", "class_weight": "balanced", "max_iter": 2000},
    "rf": {"estimator": "RandomForestClassifier", "n_estimators": 300, "class_weight": "balanced"},
    "median_stay": {"estimator": "DummyRegressor", "strategy": "median"},
    "ridge": {"estimator": "Ridge", "alpha": 1.0},
    "gb_reg": {"estimator": "GradientBoostingRegressor", "n_estimators": 100},
}


def make_triage_model(name, seed=42):
    """Fresh, unfitted triage baseline."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                      random_state=seed, n_jobs=1)
    raise ValueError(f"Unknown triage baseline {name!r}; choose from {TRIAGE_NAMES}")


def make_stay_model(name, seed=42):
    """Fresh, unfitted stay baseline (target = standardised log-stay)."""
    if name == "median_stay":
        # predicts the training median; median of z-scores == z-score of the median stay
        return DummyRegressor(strategy="median")
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "gb_reg":
        return GradientBoostingRegressor(random_state=seed)
    raise ValueError(f"Unknown stay baseline {name!r}; choose from {STAY_NAMES}")


def triage_fit_predict(name, seed=42):
    """Build the function that src.cv.run_cv calls once per fold."""
    def fit_predict(fold):
        model = make_triage_model(name, seed)
        model.fit(fold.X_train, fold.y_train)
        return {"triage_pred": model.predict(fold.X_val)}
    return fit_predict


def stay_fit_predict(name, seed=42):
    """Same for stay. Rows with NaN stay (CL-01) are left out of training."""
    def fit_predict(fold):
        ok = ~np.isnan(fold.z_train)
        model = make_stay_model(name, seed)
        model.fit(fold.X_train[ok], fold.z_train[ok])
        return {"stay_pred_z": model.predict(fold.X_val)}
    return fit_predict