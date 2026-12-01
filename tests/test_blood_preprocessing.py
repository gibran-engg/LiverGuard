import math

import pytest
from pydantic import ValidationError

from liverguard.errors import InputValidationError
from liverguard.preprocessing.blood import TECHNICAL_BOUNDS, prepare_blood_input, resolve_unit
from liverguard.schemas import BloodInput


def inp(**kw):
    base = dict(albumin=dict(value=42), alp=dict(value=66), alt=dict(value=23), ast=dict(value=25),
                bilirubin=dict(value=7))
    base.update(kw)
    return BloodInput.model_validate(base)


def codes(exc):
    return [d["code"] for d in exc.value.details]


def test_canonical_units_pass_through():
    p = prepare_blood_input(inp())
    assert p.values == dict(alb=42, alp=66, alt=23, ast=25, bil=7)
    assert p.missing == [] and p.conversions == {}


@pytest.mark.parametrize("field,key,value,unit,expected", [
    ("albumin", "alb", 4.2, "g/dL", 42.0),
    ("bilirubin", "bil", 1.0, "mg/dL", 17.1),
    ("alt", "alt", 0.5, "ukat/L", 30.0),
    ("ast", "ast", 30, "IU/L", 30.0),
    ("bilirubin", "bil", 7, "µmol/L", 7.0),      # micro sign
    ("bilirubin", "bil", 7, "UMOL/L", 7.0),           # case-insensitive
])
def test_unit_conversion(field, key, value, unit, expected):
    p = prepare_blood_input(inp(**{field: dict(value=value, unit=unit)}))
    assert math.isclose(p.values[key], expected)
    if resolve_unit(key, unit)[1] != 1.0:
        assert p.conversions[field]["converted_value"] == pytest.approx(expected)


def test_unsupported_unit_rejected():
    with pytest.raises(InputValidationError) as e:
        prepare_blood_input(inp(albumin=dict(value=42, unit="mmol/L")))
    assert codes(e) == ["unsupported_unit"]


@pytest.mark.parametrize("field,key", [("albumin", "alb"), ("alp", "alp"), ("alt", "alt"), ("ast", "ast"),
                                       ("bilirubin", "bil")])
def test_outside_technical_range_rejected(field, key):
    lo, hi = TECHNICAL_BOUNDS[key]
    with pytest.raises(InputValidationError) as e:
        prepare_blood_input(inp(**{field: dict(value=hi + 1)}))
    assert codes(e) == ["outside_technical_range"]
    prepare_blood_input(inp(**{field: dict(value=hi)}))     # bounds are inclusive


def test_negative_rejected():
    with pytest.raises(InputValidationError):
        prepare_blood_input(inp(alt=dict(value=-3)))


def test_unit_error_caught_before_range():
    # 4.2 g/L albumin would be out of range, but 4.2 g/dL = 42 g/L is fine
    assert prepare_blood_input(inp(albumin=dict(value=4.2, unit="g/dL"))).values["alb"] == pytest.approx(42)
    with pytest.raises(InputValidationError):
        prepare_blood_input(inp(albumin=dict(value=4.2, unit="g/L")))


def test_one_missing_allowed_two_rejected():
    p = prepare_blood_input(inp(alp=dict(value=None)), max_missing=1)
    assert p.missing == ["alp"] and p.values["alp"] is None
    assert math.isnan(p.to_frame().loc[0, "alp"])
    with pytest.raises(InputValidationError) as e:
        prepare_blood_input(inp(alp=dict(value=None), albumin=None), max_missing=1)
    assert "too_many_missing" in codes(e)


def test_all_missing_rejected():
    with pytest.raises(InputValidationError):
        prepare_blood_input(BloodInput())


def test_training_range_warning():
    p = prepare_blood_input(inp(alt=dict(value=500)), training_ranges={"alt": [0.9, 118.1]})
    assert [w.code for w in p.warnings] == ["outside_training_range"]


def test_multiple_errors_reported_together():
    with pytest.raises(InputValidationError) as e:
        prepare_blood_input(inp(albumin=dict(value=1000), bilirubin=dict(value=1, unit="furlongs")))
    assert sorted(codes(e)) == ["outside_technical_range", "unsupported_unit"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc"])
def test_schema_rejects_non_numbers(bad):
    with pytest.raises(ValidationError):
        inp(alt=dict(value=bad))


def test_schema_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        BloodInput.model_validate(dict(albumin=dict(value=42), ggt=dict(value=30)))
