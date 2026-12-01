"""Behaviour of the rule-based consistency report. Predictions here are hand-written objects (no patient data)."""
import pytest

from liverguard.fusion import RuleBasedConsistency, get_method
from liverguard.schemas import Issue, ModelPrediction, PredictionStatus

BLOOD_CLASSES = ["Normal", "Hepatitis", "Cirrhosis"]
US_CLASSES = ["Normal", "Fatty Liver", "Cirrhosis"]


def pred(modality, top=None, margin=0.6, status=PredictionStatus.ok, warnings=(), errors=()):
    classes = BLOOD_CLASSES if modality == "blood" else US_CLASSES
    scores = None
    if status == PredictionStatus.ok:
        others = [c for c in classes if c != top]
        scores = {top: (1 + margin) / 2, others[0]: (1 - margin) / 2, others[1]: 0.0}
    return ModelPrediction(modality=modality, status=status, supported_classes=classes,
                           predicted_class=top if status == PredictionStatus.ok else None, class_scores=scores,
                           top_margin=margin if status == PredictionStatus.ok else None,
                           warnings=list(warnings), errors=list(errors))


ENGINE = RuleBasedConsistency(low_margin_threshold=0.2)


@pytest.mark.parametrize("b,u,expected", [
    ("Normal", "Normal", "consistent"),
    ("Cirrhosis", "Cirrhosis", "consistent"),
    ("Normal", "Cirrhosis", "disagreement"),
    ("Cirrhosis", "Normal", "disagreement"),
    ("Normal", "Fatty Liver", "not_directly_comparable"),
    ("Cirrhosis", "Fatty Liver", "not_directly_comparable"),
    ("Hepatitis", "Normal", "not_directly_comparable"),
    ("Hepatitis", "Cirrhosis", "not_directly_comparable"),
    ("Hepatitis", "Fatty Liver", "not_directly_comparable"),
])
def test_decision_table(b, u, expected):
    r = ENGINE.evaluate(pred("blood", b), pred("ultrasound", u))
    assert r.status == expected
    assert r.combined_class is None                    # never a fused diagnosis
    assert r.top_classes == {"blood": b, "ultrasound": u}
    assert r.limitations


def test_not_comparable_explains_missing_class():
    r = ENGINE.evaluate(pred("blood", "Normal"), pred("ultrasound", "Fatty Liver"))
    assert "no 'Fatty Liver' class" in r.summary
    r = ENGINE.evaluate(pred("blood", "Hepatitis"), pred("ultrasound", "Normal"))
    assert "no 'Hepatitis' class" in r.summary


@pytest.mark.parametrize("status", [PredictionStatus.not_provided, PredictionStatus.unavailable,
                                    PredictionStatus.rejected_input, PredictionStatus.error])
def test_missing_or_failed_modality_is_single_modality(status):
    r = ENGINE.evaluate(pred("blood", "Cirrhosis"), pred("ultrasound", status=status,
                                                         errors=[Issue(code="x", message="boom")]))
    assert r.status == "single_modality" and r.top_classes["ultrasound"] is None
    assert r.modality_status["ultrasound"] == status
    if status != PredictionStatus.not_provided:            # failures are flagged, never treated as predictions
        assert any(f.code == f"ultrasound_{status.value}" and "boom" in f.message for f in r.flags)
    else:
        assert not any(f.field == "ultrasound" for f in r.flags)


def test_neither_valid():
    r = ENGINE.evaluate(pred("blood", status=PredictionStatus.unavailable),
                        pred("ultrasound", status=PredictionStatus.not_provided))
    assert r.status == "no_valid_prediction" and r.combined_class is None


def test_low_separation_flag():
    r = ENGINE.evaluate(pred("blood", "Normal", margin=0.05), pred("ultrasound", "Normal", margin=0.5))
    low = [f for f in r.flags if f.code == "low_separation"]
    assert [f.field for f in low] == ["blood"]
    assert r.status == "consistent"                    # flags never change the comparison itself


def test_warnings_are_surfaced():
    r = ENGINE.evaluate(pred("blood", "Normal", warnings=[Issue(code="value_imputed", message="m")]),
                        pred("ultrasound", "Normal"))
    assert any(f.code == "has_warnings" and f.field == "blood" for f in r.flags)


def test_registry():
    m = get_method("rule_based_consistency", low_margin_threshold=0.3)
    assert m.low_margin_threshold == 0.3
    with pytest.raises(ValueError):
        get_method("stacked_magic")
