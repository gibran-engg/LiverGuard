"""Shared fixtures. Mock artifacts are tiny models built in a temp folder: tests never need the trained models.
Tests that use the real artifacts in models/ are skipped when those files are absent."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REAL_BLOOD = ROOT / "models" / "blood" / "blood_model.joblib"
REAL_US = ROOT / "models" / "ultrasound" / "ultrasound_model.pt"
DATASET_US = ROOT / "data" / "dataset" / "ultrasound"
INTERIM_US = ROOT / "data" / "interim" / "ultrasound"


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except ImportError:
        return False


needs_torch = pytest.mark.skipif(not have_torch(), reason="PyTorch not installed")


@pytest.fixture
def mock_blood_artifact(tmp_path) -> Path:
    """A small pipeline with the same structure as training/train_blood.py, fitted on hand-made rows (TEST FIXTURE,
    not patient data)."""
    import joblib
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    feats = ["alb", "alp", "alt", "ast", "bil"]
    rng = np.random.default_rng(0)
    centres = {"Normal": [42, 66, 23, 25, 7], "Hepatitis": [43, 37, 18, 47, 13], "Cirrhosis": [33, 68, 6, 93, 34]}
    rows, labels = [], []
    for c, mu in centres.items():
        rows += list(np.abs(rng.normal(mu, np.array(mu) * 0.1, (20, 5))))
        labels += [c] * 20
    X = pd.DataFrame(rows, columns=feats)
    log = ColumnTransformer([("log1p", FunctionTransformer(np.log1p), [1, 2, 3, 4])], remainder="passthrough")
    model = make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X, labels)
    p = tmp_path / "blood" / "blood_model.joblib"
    p.parent.mkdir()
    joblib.dump(dict(model=model, classes=list(model.classes_), features=feats), p)
    return p


US_CLASSES_3 = ["Normal", "Fatty Liver", "Cirrhosis"]                 # an older checkpoint, before Hepatitis
US_CLASSES_4 = ["Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"]


@pytest.fixture
def mock_us_artifact(tmp_path) -> Path:
    """A randomly initialised 3-class ResNet18 in the train_ultrasound.py checkpoint format (TEST FIXTURE)."""
    return make_us_checkpoint(tmp_path / "us3", US_CLASSES_3)


@pytest.fixture
def mock_us_artifact_4(tmp_path) -> Path:
    """The same, with the 4 classes the current training script produces (TEST FIXTURE)."""
    return make_us_checkpoint(tmp_path / "us4", US_CLASSES_4)


def make_us_checkpoint(tmp_path, classes) -> Path:
    if not have_torch():
        pytest.skip("PyTorch not installed")
    import torch
    from torch import nn
    from torchvision import models
    torch.manual_seed(0)
    net = models.resnet18(weights=None)
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, len(classes)))
    p = tmp_path / "ultrasound" / "ultrasound_model.pt"
    p.parent.mkdir(parents=True)
    torch.save(dict(state_dict=net.state_dict(), classes=list(classes), arch="resnet18",
                    image_size=224, pixel_mean=0.122, pixel_std=0.132, temperature=1.4, imagenet_init=False,
                    frozen_backbone=False), p)
    return p


def png_bytes(arr: np.ndarray, fmt: str = "PNG", mode: str | None = None) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr) if mode is None else Image.fromarray(arr, mode=mode)
    im.save(buf, format=fmt)
    return buf.getvalue()


def synthetic_scan(h: int = 480, w: int = 640, seed: int = 0) -> np.ndarray:
    """A fake 'scan': textured grey fan on a black background (TEST FIXTURE; not an ultrasound image)."""
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w), np.uint8)
    a[40:h - 30, 60:w - 60] = rng.integers(40, 160, (h - 70, w - 120), dtype=np.uint8)
    return a


@pytest.fixture
def scan_png() -> bytes:
    return png_bytes(synthetic_scan())
