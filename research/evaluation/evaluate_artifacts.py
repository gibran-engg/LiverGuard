"""Re-evaluate the saved model artifacts THROUGH THE INFERENCE SERVICES and compare with the saved training metrics.

This checks two things at once: that the stored metrics belong to the stored artifact, and that inference
preprocessing equals training preprocessing (any mismatch shows up as a metric difference).

    python research/evaluation/evaluate_artifacts.py            # both models, whatever is present
    python research/evaluation/evaluate_artifacts.py --blood    # blood only

Writes research/evaluation/results/artifact_check.json. Nothing is trained; data splits are read from data/dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from liverguard.config.settings import get_settings  # noqa: E402
from liverguard.inference import BloodModelService, UltrasoundModelService  # noqa: E402
from liverguard.schemas import BloodInput  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


def summarise(y, p, classes):
    present = [c for c in classes if (np.asarray(y) == c).any()]
    rec = recall_score(y, p, labels=present, average=None, zero_division=0)
    return dict(n=len(y), balanced_accuracy=round(float(balanced_accuracy_score(y, p)), 4),
                recall={c: round(float(r), 3) for c, r in zip(present, rec)})


def blood(settings):
    svc = BloodModelService(settings.blood_model_path, max_missing=5)
    if not svc.load():
        return dict(status="unavailable", reason=svc.load_error.message)
    # Same file rule as training/train_blood.py: every class CSV except the *_normalised copies. This includes the
    # synthetic Fatty Liver file (Fatty Liver/Fatty_Liver_.csv), whose name does not end in _raw_clean.csv.
    files = sorted(p for p in (ROOT / "data/dataset/bloodwork").glob("*/*.csv") if not p.name.endswith("_normalised.csv"))
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    test = df[df.split == "test"]
    names = [("albumin", "alb"), ("alp", "alp"), ("alt", "alt"), ("ast", "ast"), ("bilirubin", "bil")]
    # A missing value is sent as "not measured" (null), so the saved pipeline imputes it exactly as in training.
    pred = [svc.predict(BloodInput.model_validate(
                {f: {"value": None if pd.isna(r[k]) else float(r[k])} for f, k in names})).predicted_class
            for _, r in test.iterrows()]
    ours = summarise(test.label.values, pred, list(svc.supported_classes))
    saved_file = settings.blood_model_dir / "blood_metrics.json"
    saved = json.loads(saved_file.read_text())["test"]["balanced_accuracy"] if saved_file.exists() else None
    return dict(status="ok", model_version=svc.model_version, test=ours, saved_test_balanced_accuracy=saved,
                matches_saved=None if saved is None else abs(ours["balanced_accuracy"] - saved) < 1e-4)


def ultrasound(settings):
    svc = UltrasoundModelService(settings.ultrasound_model_path, settings=settings)
    if not svc.load():
        return dict(status="unavailable", reason=svc.load_error.message)
    d = ROOT / "data/dataset/ultrasound"
    man = pd.read_csv(d / "manifest.csv")
    classes = list(svc.supported_classes)           # the checkpoint's own classes (3 for older models, 4 with Hepatitis)
    man = man[man.label.isin(classes)]
    out = dict(status="ok", model_version=svc.model_version, splits={})
    saved_file = settings.ultrasound_model_dir / "ultrasound_metrics.json"
    saved = json.loads(saved_file.read_text())["results"] if saved_file.exists() else {}
    for split in ("val", "test", "external_test"):
        part = man[man.split == split]
        pred = np.array([svc.predict((d / p).read_bytes(), "preprocessed_224").predicted_class for p in part.path])
        res = summarise(part.label.values, pred, classes)
        res["per_source"] = {s: summarise(part.label.values[part.source.values == s],
                                          pred[part.source.values == s], classes)
                             for s in sorted(part.source.unique())}
        if split in saved:
            res["saved_balanced_accuracy"] = round(saved[split]["balanced_accuracy"], 4)
            res["matches_saved"] = abs(res["balanced_accuracy"] - res["saved_balanced_accuracy"]) < 1e-3
        out["splits"][split] = res
        print(f"ultrasound {split:14s} balanced_acc {res['balanced_accuracy']:.3f} "
              f"(saved {res.get('saved_balanced_accuracy')})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blood", action="store_true")
    ap.add_argument("--ultrasound", action="store_true")
    a = ap.parse_args()
    both = not (a.blood or a.ultrasound)
    s = get_settings()
    res = {}
    if a.blood or both:
        res["blood"] = blood(s)
        print("blood:", json.dumps(res["blood"], indent=1))
    if a.ultrasound or both:
        res["ultrasound"] = ultrasound(s)
    OUT.mkdir(exist_ok=True)
    (OUT / "artifact_check.json").write_text(json.dumps(res, indent=2))
    print("written", OUT / "artifact_check.json")


if __name__ == "__main__":
    main()
