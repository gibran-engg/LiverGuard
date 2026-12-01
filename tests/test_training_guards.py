"""Training scripts must never silently overwrite artifacts; --card-only must work without training.
These run the scripts as subprocesses but exit before any training happens."""
import json
import subprocess
import sys

from conftest import ROOT, needs_torch


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=300)


def test_train_blood_refuses_to_overwrite(tmp_path):
    (tmp_path / "blood_model.joblib").write_bytes(b"existing")
    r = run("training/train_blood.py", "--out-dir", str(tmp_path))
    assert r.returncode != 0 and "already exists" in (r.stderr + r.stdout)
    assert (tmp_path / "blood_model.joblib").read_bytes() == b"existing"


@needs_torch
def test_train_ultrasound_refuses_to_overwrite(tmp_path):
    (tmp_path / "ultrasound_model.pt").write_bytes(b"existing")
    r = run("training/train_ultrasound.py", "--out-dir", str(tmp_path))
    assert r.returncode != 0 and "already exists" in (r.stderr + r.stdout)
    assert (tmp_path / "ultrasound_model.pt").read_bytes() == b"existing"


@needs_torch
def test_card_only_writes_card_for_existing_checkpoint(mock_us_artifact):
    out = mock_us_artifact.parent
    split = dict(n=10, accuracy=0.5, balanced_accuracy=0.5, per_class={"Normal": dict(recall=0.5)},
                 per_source={"X": dict(balanced_accuracy=0.5)})
    metrics = dict(frozen_backbone=False, imagenet_init=True, temperature=1.4, epochs_run=3,
                   results={s: split for s in ("val", "test", "external_test")})     # TEST FIXTURE values
    (out / "ultrasound_metrics.json").write_text(json.dumps(metrics))
    r = run("training/train_ultrasound.py", "--card-only", "--out-dir", str(out))
    assert r.returncode == 0, r.stderr
    card = json.loads((out / "model_card.json").read_text())
    assert card["model_id"] == "us-resnet18-finetuned" and card["artifact_file"] == "ultrasound_model.pt"
    from liverguard.inference.ultrasound import UltrasoundModelService
    svc = UltrasoundModelService(mock_us_artifact)
    assert svc.load() and svc.model_version.startswith("us-resnet18-finetuned@") and not svc.load_warnings


def test_prep_04_refuses_without_force():
    r = run("data/prep/04_build_ultrasound_final.py")
    assert r.returncode != 0
    assert "Nothing was deleted" in (r.stderr + r.stdout)
    assert (ROOT / "data/dataset/ultrasound/manifest.csv").exists()
