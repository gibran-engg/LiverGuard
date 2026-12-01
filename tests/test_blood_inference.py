import json

import joblib
import pandas as pd
import pytest

from conftest import REAL_BLOOD, ROOT
from liverguard.errors import InputValidationError, ModelUnavailableError
from liverguard.inference.artifacts import write_model_card
from liverguard.inference.blood import BloodModelService
from liverguard.schemas import BloodInput, PredictionStatus

GOOD = dict(albumin=dict(value=42), alp=dict(value=66), alt=dict(value=23), ast=dict(value=25),
            bilirubin=dict(value=7))


def test_predict_ok(mock_blood_artifact):
    svc = BloodModelService(mock_blood_artifact)
    r = svc.predict(BloodInput.model_validate(GOOD))
    assert r.status == PredictionStatus.ok and r.modality == "blood"
    assert set(r.class_scores) == {"Normal", "Hepatitis", "Cirrhosis"}
    assert sum(r.class_scores.values()) == pytest.approx(1, abs=1e-5)
    assert r.predicted_class == max(r.class_scores, key=r.class_scores.get)
    assert r.score_type == "uncalibrated_model_score"
    assert 0 <= r.top_margin <= 1
    assert "confidence" not in r.model_dump()
    assert any(w.code == "artifact_metadata" for w in r.warnings)        # mock has no model card


def test_missing_value_is_imputed_by_saved_pipeline(mock_blood_artifact):
    svc = BloodModelService(mock_blood_artifact)
    r = svc.predict(BloodInput.model_validate({**GOOD, "alp": {"value": None}}))
    imp = svc.model.named_steps["simpleimputer"].statistics_[1]
    assert r.metadata["imputed_values"]["alp"] == pytest.approx(imp, abs=1e-3)
    assert any(w.code == "value_imputed" and w.field == "alp" for w in r.warnings)


def test_unit_conversion_gives_same_scores(mock_blood_artifact):
    svc = BloodModelService(mock_blood_artifact)
    a = svc.predict(BloodInput.model_validate(GOOD))
    b = svc.predict(BloodInput.model_validate({**GOOD, "albumin": {"value": 4.2, "unit": "g/dL"},
                                               "bilirubin": {"value": 7 / 17.1, "unit": "mg/dL"}}))
    assert a.class_scores == pytest.approx(b.class_scores, abs=1e-6)
    assert any(w.code == "unit_converted" for w in b.warnings)


def test_invalid_input_raises(mock_blood_artifact):
    with pytest.raises(InputValidationError):
        BloodModelService(mock_blood_artifact).predict(BloodInput.model_validate({**GOOD, "alt": {"value": 5000}}))


def test_missing_artifact_unavailable(tmp_path):
    svc = BloodModelService(tmp_path / "nope.joblib")
    assert svc.load() is False and not svc.available
    with pytest.raises(ModelUnavailableError):
        svc.predict(BloodInput.model_validate(GOOD))
    assert svc.describe()["available"] is False


def test_corrupt_artifact_unavailable(tmp_path):
    p = tmp_path / "blood_model.joblib"
    p.write_bytes(b"not a pickle")
    svc = BloodModelService(p)
    assert svc.load() is False and "could not be loaded" in svc.load_error.message


def test_wrong_format_artifact_unavailable(tmp_path):
    p = tmp_path / "blood_model.joblib"
    joblib.dump({"model": None, "classes": [], "features": ["x"]}, p)
    assert BloodModelService(p).load() is False


def test_model_card_used_and_sha_checked(mock_blood_artifact):
    card = write_model_card(mock_blood_artifact, dict(model_id="mock-blood", limitations=["mock limitation"],
                                                      training_ranges={"alt": [1, 50]}))
    svc = BloodModelService(mock_blood_artifact)
    r = svc.predict(BloodInput.model_validate({**GOOD, "alt": {"value": 80}}))
    assert r.model_version.startswith("mock-blood@") and r.limitations == ["mock limitation"]
    assert any(w.code == "outside_training_range" for w in r.warnings)
    assert not any(w.code == "artifact_metadata" for w in r.warnings)
    data = json.loads(card.read_text())
    data["artifact_sha256"] = "0" * 64                     # card now describes a different file
    card.write_text(json.dumps(data))
    svc2 = BloodModelService(mock_blood_artifact)
    r2 = svc2.predict(BloodInput.model_validate(GOOD))
    assert any("mismatch" in w.message for w in r2.warnings) and "no-card" in r2.model_version


@pytest.mark.skipif(not REAL_BLOOD.exists(), reason="trained blood model not present")
def test_real_artifact_reproduces_saved_test_metrics():
    """Inference path (schema -> validation -> saved pipeline) must reproduce the training script's test result."""
    from sklearn.metrics import balanced_accuracy_score
    svc = BloodModelService(REAL_BLOOD)
    data = ROOT / "data/dataset/bloodwork"            # same files as training/train_blood.py
    df = pd.concat([pd.read_csv(p) for p in data.glob("*/*.csv") if not p.name.endswith("_normalised.csv")])
    test = df[df.split == "test"]
    preds = []
    for _, row in test.iterrows():
        body = {f: {"value": float(row[k])} for f, k in
                [("albumin", "alb"), ("alp", "alp"), ("alt", "alt"), ("ast", "ast"), ("bilirubin", "bil")]}
        preds.append(svc.predict(BloodInput.model_validate(body)).predicted_class)
    saved = json.loads((REAL_BLOOD.parent / "blood_metrics.json").read_text())
    assert balanced_accuracy_score(test.label, preds) == pytest.approx(saved["test"]["balanced_accuracy"], abs=1e-9)
