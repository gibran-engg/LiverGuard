"""PredictionService: each modality runs independently and failures become explicit statuses."""
from liverguard.config.settings import Settings
from liverguard.inference import BloodModelService, UltrasoundModelService
from liverguard.schemas import BloodInput, PredictionStatus
from liverguard.services import PredictionService

from conftest import needs_torch

GOOD = BloodInput.model_validate(dict(albumin=dict(value=42), alp=dict(value=66), alt=dict(value=23),
                                      ast=dict(value=25), bilirubin=dict(value=7)))


def service(blood_path, us_path):
    s = Settings()
    return PredictionService(s, BloodModelService(blood_path), UltrasoundModelService(us_path, settings=s))


def test_blood_only_with_missing_us_model(mock_blood_artifact, tmp_path):
    svc = service(mock_blood_artifact, tmp_path / "none.pt")
    svc.load_models()
    r = svc.predict_combined(GOOD, b"\x89PNG...", "raw_scan")
    assert r.blood.status == PredictionStatus.ok
    assert r.ultrasound.status == PredictionStatus.unavailable and r.ultrasound.errors
    assert r.consistency.status == "single_modality"
    assert "not a medical device" in r.disclaimer


@needs_torch
def test_rejected_blood_does_not_block_ultrasound(mock_blood_artifact, mock_us_artifact, scan_png):
    svc = service(mock_blood_artifact, mock_us_artifact)
    bad = BloodInput.model_validate(dict(albumin=dict(value=4000)))
    r = svc.predict_combined(bad, scan_png)
    assert r.blood.status == PredictionStatus.rejected_input
    assert {e.code for e in r.blood.errors} >= {"outside_technical_range", "too_many_missing"}
    assert r.ultrasound.status == PredictionStatus.ok
    assert r.consistency.status == "single_modality"


@needs_torch
def test_both_valid(mock_blood_artifact, mock_us_artifact, scan_png):
    r = service(mock_blood_artifact, mock_us_artifact).predict_combined(GOOD, scan_png)
    assert r.blood.is_valid and r.ultrasound.is_valid
    assert r.consistency.status in {"consistent", "disagreement", "not_directly_comparable"}
    assert r.consistency.combined_class is None


def test_unexpected_exception_is_contained(mock_blood_artifact, tmp_path, monkeypatch):
    svc = service(mock_blood_artifact, tmp_path / "none.pt")

    def boom(*a, **k):
        raise RuntimeError("bug")
    monkeypatch.setattr(svc.blood, "predict", boom)
    r = svc.predict_combined(GOOD, None)
    assert r.blood.status == PredictionStatus.error and r.blood.errors[0].code == "internal_error"
    assert r.ultrasound.status == PredictionStatus.not_provided
    assert r.consistency.status == "no_valid_prediction"
