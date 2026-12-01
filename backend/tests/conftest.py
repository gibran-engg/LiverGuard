import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from conftest import mock_blood_artifact, mock_us_artifact, scan_png  # noqa: E402,F401  (shared fixtures)

from backend.app.main import create_app  # noqa: E402
from liverguard.config.settings import Settings  # noqa: E402
from liverguard.inference import BloodModelService, UltrasoundModelService  # noqa: E402
from liverguard.services import PredictionService  # noqa: E402


def make_client(blood_path, us_path, **settings_kw):
    s = Settings(**settings_kw)
    svc = PredictionService(s, BloodModelService(blood_path, max_missing=s.blood_max_missing),
                            UltrasoundModelService(us_path, settings=s))
    return TestClient(create_app(settings=s, service=svc))


@pytest.fixture
def client(mock_blood_artifact, mock_us_artifact):
    with make_client(mock_blood_artifact, mock_us_artifact) as c:
        yield c


@pytest.fixture
def client_no_models(tmp_path):
    with make_client(tmp_path / "a.joblib", tmp_path / "b.pt") as c:
        yield c
