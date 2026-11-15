# training

Reads `data/dataset/*`, trains, evaluates, and saves artifacts to `backend/models/`.

| Script | Hardware | Output (in `backend/models/`) |
|---|---|---|
| `train_blood.py` | any CPU, seconds | `blood_model.joblib`, `blood_metrics.json` |
| `train_ultrasound.py` | NVIDIA GPU (RTX 4050 target), roughly 10-20 min | `ultrasound_model.pt`, `ultrasound_metrics.json`, `ultrasound_curves.png`, `ultrasound_confusion_test.png` |

Run from the project root (environment setup: `docs/SETUP.md`):

```bash
python training/train_blood.py
python training/train_ultrasound.py
```

Protocol shared by both scripts
- model selection uses the train (and validation) splits only;
- the held-out test split is evaluated once, after selection;
- metrics (balanced accuracy, per-class precision/recall, confusion matrix) are written to JSON so the UI shows
  saved results and never hard-coded numbers.

The ultrasound model is a ResNet18 **initialised from ImageNet** and fine-tuned: state this in the report.
Planned next: `fusion.py` (late fusion on simulated pairs) and `evaluate_fusion.py`.
`experiments/` holds one-off studies (e.g. `blood_sample_size.py`).
