import json

import numpy as np
import pandas as pd
import pytest

from conftest import DATASET_US, REAL_US, needs_torch, png_bytes, synthetic_scan
from liverguard.errors import InputValidationError, ModelUnavailableError
from liverguard.inference.ultrasound import UltrasoundModelService
from liverguard.schemas import PredictionStatus


@needs_torch
def test_predict_ok_and_deterministic(mock_us_artifact, scan_png):
    svc = UltrasoundModelService(mock_us_artifact)
    a, b = svc.predict(scan_png), svc.predict(scan_png)
    assert a.status == PredictionStatus.ok and a.modality == "ultrasound"
    assert set(a.class_scores) == {"Normal", "Fatty Liver", "Cirrhosis"}
    assert sum(a.class_scores.values()) == pytest.approx(1, abs=1e-5)
    assert a.class_scores == b.class_scores                          # eval mode: no dropout, no augmentation
    assert a.score_type == "softmax_temperature_scaled_on_internal_validation"
    assert a.metadata["input_kind"] == "raw_scan" and a.metadata["temperature"] == 1.4


@needs_torch
def test_four_class_checkpoint_reports_its_classes(mock_us_artifact_4, mock_us_artifact, scan_png):
    four = UltrasoundModelService(mock_us_artifact_4).predict(scan_png)
    assert set(four.class_scores) == set(four.supported_classes) == {"Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"}
    three = UltrasoundModelService(mock_us_artifact).predict(scan_png)     # older 3-class models still load
    assert set(three.supported_classes) == {"Normal", "Fatty Liver", "Cirrhosis"}


@needs_torch
def test_rgb_upload_warns(mock_us_artifact):
    rgb = np.stack([synthetic_scan()] * 3, axis=-1)
    r = UltrasoundModelService(mock_us_artifact).predict(png_bytes(rgb))
    assert any(w.code == "converted_to_grayscale" for w in r.warnings)


@needs_torch
def test_invalid_image_raises_validation(mock_us_artifact):
    with pytest.raises(InputValidationError):
        UltrasoundModelService(mock_us_artifact).predict(b"garbage")


def test_missing_artifact_unavailable(tmp_path):
    svc = UltrasoundModelService(tmp_path / "missing.pt")
    assert svc.load() is False
    with pytest.raises(ModelUnavailableError):
        svc.predict(b"x")


@needs_torch
def test_corrupt_checkpoint_unavailable(tmp_path):
    p = tmp_path / "ultrasound_model.pt"
    p.write_bytes(b"\x00" * 100)
    svc = UltrasoundModelService(p)
    assert svc.load() is False and "could not be read" in svc.load_error.message


@needs_torch
@pytest.mark.parametrize("change,msg", [({"arch": "vgg16"}, "Unsupported architecture"),
                                        ({"temperature": 0.0}, "Implausible temperature"),
                                        ({"classes": ["Normal", "Hepatitis", "X"]}, "unexpected classes")])
def test_bad_checkpoint_fields(tmp_path, mock_us_artifact, change, msg):
    import torch
    ck = torch.load(mock_us_artifact, weights_only=True)
    ck.update(change)
    p = tmp_path / "bad.pt"
    torch.save(ck, p)
    svc = UltrasoundModelService(p)
    assert svc.load() is False and msg in svc.load_error.message


@needs_torch
def test_mismatched_weights_unavailable(tmp_path, mock_us_artifact):
    import torch
    ck = torch.load(mock_us_artifact, weights_only=True)
    ck["state_dict"].pop("fc.1.weight")
    p = tmp_path / "bad.pt"
    torch.save(ck, p)
    assert UltrasoundModelService(p).load() is False


@needs_torch
@pytest.mark.skipif(not REAL_US.exists(), reason="trained ultrasound model not present")
def test_real_artifact_reproduces_saved_test_metrics():
    """Inference service on dataset PNGs (input_kind=preprocessed_224) must reproduce the training script's
    balanced accuracy on the internal test split."""
    from sklearn.metrics import balanced_accuracy_score
    svc = UltrasoundModelService(REAL_US)
    man = pd.read_csv(DATASET_US / "manifest.csv")
    test = man[man.split == "test"]
    preds = [svc.predict((DATASET_US / p).read_bytes(), "preprocessed_224").predicted_class for p in test.path]
    saved = json.loads((REAL_US.parent / "ultrasound_metrics.json").read_text())
    assert balanced_accuracy_score(test.label, preds) == pytest.approx(saved["results"]["test"]["balanced_accuracy"],
                                                                       abs=1e-9)
