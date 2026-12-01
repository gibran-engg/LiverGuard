# training

Reads `data/dataset/*`, trains, evaluates, and saves artifacts to `models/<modality>/`, each with a
`model_card.json` (artifact sha256, git commit, data fingerprint, library versions, evaluation summary,
limitations) that the inference code reads.

| Script | Hardware | Output (in `models/blood/` or `models/ultrasound/`) |
|---|---|---|
| `train_blood.py` | any CPU, ~2-3 min | `blood_model.joblib`, `blood_metrics.json`, `model_card.json` |
| `train_ultrasound.py` | NVIDIA GPU, a few minutes (CPU: `--freeze-backbone --workers 0`, ~7 min/epoch) | `ultrasound_model.pt`, `ultrasound_metrics.json`, `model_card.json`, `ultrasound_curves.png`, `ultrasound_confusion_test.png` |

Run from the project root (setup: `HOW_TO_RUN.md`):

```bash
python training/train_blood.py
python training/train_ultrasound.py
```

Both scripts **refuse to overwrite** an existing model: pass `--overwrite`, or `--out-dir` to write elsewhere
(`--out-dir backend/models` reproduces the old layout).

Protocol shared by both scripts
- model selection uses the train (and validation) splits only;
- test splits are used for reporting (one exception for the blood model, disclosed in `docs/METHODOLOGY.md`);
- metrics (balanced accuracy, per-class precision/recall, confusion matrix) are written to JSON, and the UI shows
  saved results, never hard-coded numbers.

The ultrasound model is a ResNet18 **initialised from ImageNet** and fine-tuned: state this in the report.
`train_blood.py` augments Hepatitis and Cirrhosis with SMOTE (training rows only); `--no-augment` turns it off.

There is no fusion training script, by design: there are no paired data (see `docs/METHODOLOGY.md`, "Fusion").

`experiments/` holds one-off studies and their outputs (left in place because their paths are relative):
- `blood_sample_size.py`: learning curve on real records (needs `data/interim`).
- `blood_augmentation.py`: augmentation methods compared by CV → `blood_augmentation_results.csv`.
- `ultrasound_source_check.py`: can source appearance alone predict the class? → `ultrasound_sources.png`.
- `ultrasound_fixes.py`: frozen-feature screen of preprocessing fixes on the Byra *dev* half →
  `ultrasound_fixes_dev.csv`. The `--final` run on the *hold* half has not been done.
