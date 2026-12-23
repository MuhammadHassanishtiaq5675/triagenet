"""Input validation for the TriageNet web app (module M8a, spec P8-4 / P8-5).

Rule of this file (user decision, 2026-12-17)
---------------------------------------------
There are NO upper hard limits. Only INVALID input is rejected:
  * empty / missing required fields, text, booleans, NaN / infinity
  * negative numbers
  * Age below 16 (the training data starts at 16, decision CL-02)
  * category codes that do not exist (Sex = 7 has no meaning)
Everything else is accepted and predicted. If a value lies outside the range the
model saw in training (artifacts/feature_schema.json) the prediction still runs and
a SOFT WARNING is returned: "outside the training range - prediction may be less
reliable."

One more soft warning: the training preprocessor treats SpO2 below 50 as "not
measured" (rule CL-03). The app does the same, so we tell the user.

Viva view: the server is the source of truth for validation; the browser only
repeats checks for convenience. This file has no heavy imports (no torch / sklearn).
Missing value convention: JSON null / None means "not measured".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# The 14 model inputs, exactly as in master 7.1 / feature_schema.json.
INPUT_COLUMNS = [
    "Sex", "Age", "Patients number per hour", "Arrival mode", "Injury",
    "Mental", "Pain", "NRS_pain", "SBP", "DBP", "HR", "RR", "BT", "Saturation",
]

AGE_MIN = 16                    # CL-02
SATURATION_MIN_VALID = 50       # CL-03 (same value as feature_schema.json "saturation_min_valid")

# Verified dataset codes (PROJECT_PROGRESS section 8). Arrival 6 and 7 are merged
# into 5 ("Other") by preprocess.py; the form only offers 1-5.
CATEGORY_LEVELS = {
    "Sex": {1: "Female", 2: "Male"},
    "Arrival mode": {1: "Walking", 2: "Public ambulance", 3: "Private vehicle",
                     4: "Private ambulance", 5: "Other"},
    "Injury": {1: "No", 2: "Yes"},
    "Mental": {1: "Alert", 2: "Verbal", 3: "Pain", 4: "Unresponsive"},
    "Pain": {0: "No", 1: "Yes"},
}


@dataclass(frozen=True)
class NumField:
    """One numeric input. min_value = smallest accepted value (no maximum exists)."""
    name: str
    label: str
    unit: str
    min_value: float = 0.0


NUMERIC_FIELDS = {
    f.name: f for f in [
        NumField("Age", "Age", "years", min_value=AGE_MIN),
        NumField("SBP", "Systolic BP", "mmHg"),
        NumField("DBP", "Diastolic BP", "mmHg"),
        NumField("HR", "Heart rate", "/min"),
        NumField("RR", "Respiratory rate", "/min"),
        NumField("BT", "Body temperature", "°C"),
        NumField("Saturation", "SpO₂", "%"),
        NumField("NRS_pain", "Pain score (NRS)", "0-10"),
        NumField("Patients number per hour", "Patients per hour", "patients"),
    ]
}


@dataclass
class ValidationResult:
    """Outcome of validate_patient()."""
    errors: list = field(default_factory=list)     # [{"field": ..., "message": ...}]
    warnings: list = field(default_factory=list)   # [str]
    cleaned: dict = field(default_factory=dict)    # clean values (None = not measured)
    out_of_range: bool = False                     # True if a training-range warning fired

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def spo2_measured(self) -> bool:
        """False if SpO2 was left out OR is below 50 (then the model treats it as missing)."""
        value = self.cleaned.get("Saturation")
        return value is not None and value >= SATURATION_MIN_VALID

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings,
                "out_of_range": self.out_of_range}


def _fmt(x: float) -> str:
    return f"{x:g}"


def _tidy(number: float):
    """40.0 -> 40 (nicer JSON), 40.5 stays 40.5."""
    if number.is_integer() and abs(number) < 1e15:
        return int(number)
    return number


def _to_number(value) -> float:
    """Convert a JSON value to a finite float or raise ValueError (friendly text)."""
    if isinstance(value, bool):
        raise ValueError("must be a number")
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
        if value == "":
            raise ValueError("is empty")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("must be a number") from None
    if not math.isfinite(number):
        raise ValueError("must be a finite number")
    return number


def _range_pair(entry):
    """Read (min, max) from the schema entry; tolerant to dict or [min, max]."""
    if isinstance(entry, dict):
        lo, hi = entry.get("min"), entry.get("max")
    elif isinstance(entry, (list, tuple)) and len(entry) == 2:
        lo, hi = entry
    else:
        return None
    try:
        return float(lo), float(hi)
    except (TypeError, ValueError):
        return None


def validate_patient(raw, training_ranges: dict | None = None) -> ValidationResult:
    """Validate one patient dictionary.

    raw              -> dict from the web form (unknown keys are ignored)
    training_ranges  -> feature_schema["numeric_ranges_seen_in_training"]
    """
    res = ValidationResult()
    if not isinstance(raw, dict):
        res.errors.append({"field": "_body", "message": "Request must be a JSON object."})
        return res

    def err(name, message):
        res.errors.append({"field": name, "message": message})

    # ---- categorical fields (codes) ----------------------------------------
    for name, levels in CATEGORY_LEVELS.items():
        if name not in raw or raw[name] is None:
            err(name, f"{name} is required.")
            continue
        try:
            number = _to_number(raw[name])
        except ValueError as exc:
            err(name, f"{name} {exc}.")
            continue
        if not number.is_integer() or int(number) not in levels:
            allowed = ", ".join(f"{k}={v}" for k, v in levels.items())
            err(name, f"{name} must be one of: {allowed}.")
            continue
        res.cleaned[name] = int(number)

    # ---- numeric fields ----------------------------------------------------
    pain = res.cleaned.get("Pain")
    for name, spec in NUMERIC_FIELDS.items():
        value = raw.get(name)

        if name == "NRS_pain":
            if pain == 0:                      # no pain -> NRS missing, like in training
                res.cleaned[name] = None
                continue
            if pain is None:                   # Pain itself invalid -> already reported
                continue
        if name == "Saturation" and name in raw and value is None:
            res.cleaned[name] = None           # SpO2 not measured (explicit null)
            continue

        if name not in raw or value is None:
            err(name, f"{spec.label} is required.")
            continue
        try:
            number = _to_number(value)
        except ValueError as exc:
            err(name, f"{spec.label} {exc}.")
            continue

        if name == "Age":
            if number < AGE_MIN:
                err(name, f"Age must be at least {AGE_MIN} years (you entered {_fmt(number)}).")
                continue
        elif number < 0:
            err(name, f"{spec.label} cannot be negative (you entered {_fmt(number)}).")
            continue
        res.cleaned[name] = _tidy(number)

    if not res.ok:
        return res

    # ---- soft warnings -----------------------------------------------------
    for name, spec in NUMERIC_FIELDS.items():
        value = res.cleaned.get(name)
        if value is None or not training_ranges or name not in training_ranges:
            continue
        pair = _range_pair(training_ranges[name])
        if pair is None:
            continue
        lo, hi = pair
        if value < lo or value > hi:
            res.out_of_range = True
            res.warnings.append(
                f"{spec.label} {_fmt(value)} is outside the training range "
                f"({_fmt(lo)}–{_fmt(hi)}) — prediction may be less reliable.")

    sat = res.cleaned.get("Saturation")
    if sat is not None and sat < SATURATION_MIN_VALID:
        res.warnings.append(
            f"SpO₂ below {SATURATION_MIN_VALID} is treated as 'not measured' "
            f"(same rule as in training), so the value {_fmt(sat)} is ignored.")
    return res
