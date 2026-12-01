"""Blood input handling: unit conversion to the training units, technical validation, missing-value policy.

Nothing here is a clinical reference range.
* TECHNICAL_BOUNDS are the plausibility filter applied when the training data was built (data/sql/clean_blood.sql).
  Values outside them never occurred in training, so the model has no basis for them and the request is rejected.
* Training ranges (min/max actually seen in training) come from the model card. Values outside them only add a
  warning ("extrapolation").
* Imputation and scaling are NOT done here: they live inside the saved sklearn pipeline, exactly as in training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config.constants import BLOOD_FEATURES, BLOOD_FIELDS
from ..errors import InputValidationError
from ..schemas.blood import BloodInput
from ..schemas.predictions import Issue

# Multiply a value in the given unit by the factor to get the canonical unit.
# Standard metrology conversions: albumin 1 g/dL = 10 g/L; bilirubin 1 mg/dL = 17.1 umol/L;
# enzyme activity 1 ukat/L = 60 U/L, and IU/L is the same as U/L.
UNIT_FACTORS = {
    "alb": {"g/L": 1.0, "g/dL": 10.0},
    "alp": {"U/L": 1.0, "IU/L": 1.0, "ukat/L": 60.0},
    "alt": {"U/L": 1.0, "IU/L": 1.0, "ukat/L": 60.0},
    "ast": {"U/L": 1.0, "IU/L": 1.0, "ukat/L": 60.0},
    "bil": {"umol/L": 1.0, "mg/dL": 17.1},
}

# Plausibility filter from data/sql/clean_blood.sql, in canonical units (inclusive)
TECHNICAL_BOUNDS = {"alb": (5.0, 80.0), "alp": (5.0, 1500.0), "alt": (0.5, 2000.0), "ast": (1.0, 2000.0),
                    "bil": (0.0, 600.0)}

_KEY_TO_FIELD = {v["key"]: k for k, v in BLOOD_FIELDS.items()}


def normalise_unit(unit: str) -> str:
    return unit.strip().replace("µ", "u").replace("μ", "u").replace(" ", "").lower()


def resolve_unit(key: str, unit: str | None) -> tuple[str, float]:
    """Return (canonical spelling of the given unit, factor to the training unit)."""
    if unit is None or unit.strip() == "":
        canon = BLOOD_FIELDS[_KEY_TO_FIELD[key]]["unit"]
        return canon, 1.0
    wanted = normalise_unit(unit)
    for name, factor in UNIT_FACTORS[key].items():
        if normalise_unit(name) == wanted:
            return name, factor
    raise KeyError(unit)


def supported_units() -> dict[str, list[str]]:
    return {f: list(UNIT_FACTORS[d["key"]]) for f, d in BLOOD_FIELDS.items()}


@dataclass
class PreparedBlood:
    values: dict[str, float | None]                 # canonical units, keyed by feature key (alb, alp, ...)
    missing: list[str] = field(default_factory=list)  # API field names
    conversions: dict[str, dict] = field(default_factory=dict)
    warnings: list[Issue] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        row = [np.nan if self.values[k] is None else float(self.values[k]) for k in BLOOD_FEATURES]
        return pd.DataFrame([row], columns=list(BLOOD_FEATURES))


def prepare_blood_input(inp: BloodInput, max_missing: int = 1,
                        training_ranges: dict[str, list[float]] | None = None) -> PreparedBlood:
    errors: list[dict] = []
    out = PreparedBlood(values={})
    for fname, spec in BLOOD_FIELDS.items():
        key, canon_unit = spec["key"], spec["unit"]
        m = getattr(inp, fname)
        if m is None or m.value is None:
            out.values[key] = None
            out.missing.append(fname)
            continue
        try:
            unit, factor = resolve_unit(key, m.unit)
        except KeyError:
            errors.append(dict(field=fname, code="unsupported_unit",
                               message=f"{spec['label']}: unit '{m.unit}' is not supported. "
                                       f"Use one of: {', '.join(UNIT_FACTORS[key])}."))
            continue
        v = float(m.value) * factor
        if not math.isfinite(v):
            errors.append(dict(field=fname, code="not_finite", message=f"{spec['label']}: value is not a number."))
            continue
        lo, hi = TECHNICAL_BOUNDS[key]
        if not lo <= v <= hi:
            errors.append(dict(field=fname, code="outside_technical_range",
                               message=f"{spec['label']}: {v:g} {canon_unit} is outside the range accepted when the "
                                       f"training data was built ({lo:g}-{hi:g} {canon_unit}). The model has no basis "
                                       f"for such values. Check the value and its unit."))
            continue
        if factor != 1.0:
            out.conversions[fname] = dict(from_unit=unit, to_unit=canon_unit, factor=factor,
                                          original_value=float(m.value), converted_value=v)
        out.values[key] = v
        if training_ranges and key in training_ranges:
            tlo, thi = training_ranges[key]
            if not tlo <= v <= thi:
                out.warnings.append(Issue(
                    code="outside_training_range", field=fname,
                    message=f"{spec['label']} {v:g} {canon_unit} is outside the range seen in training "
                            f"({tlo:g}-{thi:g}). The model is extrapolating."))
    if len(out.missing) > max_missing:
        errors.append(dict(field=None, code="too_many_missing",
                           message=f"{len(out.missing)} of 5 values are missing ({', '.join(out.missing)}); "
                                   f"at most {max_missing} may be missing."))
    if errors:
        raise InputValidationError("Blood input rejected.", errors)
    return out
