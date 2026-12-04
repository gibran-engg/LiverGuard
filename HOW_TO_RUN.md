# How to Run LiverGuard

This guide takes you from a fresh computer to a running local demo (trained models, the API and the web page),
explains how to read the results, and shows how to call the API directly.

> LiverGuard is an academic research prototype, **not a medical device**. Its outputs are model scores, not diagnoses.

New to all this? Read [RUN_FOR_DUMMIES.md](RUN_FOR_DUMMIES.md) first: the same steps in plain English, with a glossary.

## Quick start

For someone who already has Python 3.11 and Git, on Windows PowerShell:

```powershell
git clone https://github.com/gibran-engg/LiverGuard.git
cd LiverGuard
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python training/train_blood.py
python -m uvicorn backend.app.main:app
```

Then open http://127.0.0.1:8000. The blood model works right away. The ultrasound model shows *unavailable* until a
model file is in `models/ultrasound/` (section 6). Each step is explained below.

### One command: `run_all.py`

After installing the libraries, this runs every step in order and skips what is already done:

```powershell
python run_all.py
```

It switches to `.venv` automatically, checks the libraries, trains the blood model only if `models/blood/` has no
model, trains the ultrasound model only if none exists **and** an NVIDIA GPU is available, runs the artifact evaluation,
then starts the app and opens the browser. It stops at the first failing step and prints what ran and what was skipped.

| Option | Effect |
|---|---|
| `--test` | Also run the test suite (about 6 minutes) |
| `--retrain` | Train models again even if they exist (overwrites them) |
| `--train-ultrasound-cpu` | Train the ultrasound model without a GPU (last layer only, up to ~2 hours) |
| `--rebuild-data` | Rebuild `data/dataset` from `data/zips` first. **Deletes** `data/interim/ultrasound` and `data/dataset/ultrasound`; lists uncommitted files that would be lost and asks you to type `rebuild` (`--yes` skips the prompt) |
| `--no-eval`, `--no-serve`, `--no-browser`, `--port 8080` | Skip the evaluation, skip starting the app, don't open a browser, use another port |

## What works today

| Part | Status |
|---|---|
| Training data (in the repository, `data/dataset/`) | Ready |
| Blood model training | Ready. Reproduced on 2026-12-05: test balanced accuracy 0.715 (4 classes, one synthetic) |
| Ultrasound model training | Runs; a GPU is recommended. **The model fails on images from a new scanner** (section 12) |
| Blood and ultrasound inference (`src/liverguard`) | Ready |
| Consistency check between the two models | Ready: rule-based, and never a combined diagnosis |
| API (FastAPI) and web page | Ready |
| Automated tests (`pytest`) | Ready |
| Trained models in the repository | **None.** You train them (sections 5-6) or copy them in |

## How it works (one minute)

```
web page ──► API ──► blood model       (units converted, values checked, saved training pipeline)
                 ├─► ultrasound model  (image checked, same crop as the dataset, ResNet18)
                 └─► consistency check (compares the two top classes; never fuses them)
```

The two models are independent: each can run alone, and if one fails the other still answers. Every result carries
its status, scores, warnings and known limitations. Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Before you start

1. **Python 3.11 or 3.12** from https://www.python.org/downloads/ (tick *Add python.exe to PATH*). Use one of these
   versions even if you have a newer Python: the pinned libraries and PyTorch were verified with 3.11.
2. **Git** from https://git-scm.com/downloads
3. Optional: an **NVIDIA GPU with an up-to-date driver**. It is needed only for fine-tuning the ultrasound model.

Free disk space: about 3 GB with CPU PyTorch, or 8 GB with CUDA PyTorch.

## 2. Download the project

```powershell
git clone https://github.com/gibran-engg/LiverGuard.git
```
```powershell
cd LiverGuard
```

Run every command below from this `LiverGuard` folder.

## 3. Create a Python environment

**Windows (PowerShell)**
```powershell
py -3.11 -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
If PowerShell says *running scripts is disabled*, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
then activate again.

**macOS / Linux**
```bash
python3.11 -m venv .venv
```
```bash
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Activate the environment again in every new terminal.

## 4. Install the libraries

```powershell
pip install -r requirements.txt
```
This also installs the project's own package (`src/liverguard`) in editable mode, so code changes apply immediately.

Then install PyTorch. Pick **one** line.

No NVIDIA GPU (CPU only, smaller download):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
NVIDIA GPU:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Verified on 2026-12-01 with torch 2.15.0 and torchvision 0.29.2 (CPU build). If `cu126` has no wheel for your setup,
copy the command from https://pytorch.org/get-started/locally/.

GPU users can check that PyTorch sees the card (it should print `True`):
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

PyTorch is optional for the blood side: without it, everything else still works and the ultrasound model reports
*unavailable*.

## 5. Train the blood model (about 3 minutes on a CPU)

```powershell
python training/train_blood.py
```
The run should end with these lines (scikit-learn 1.9.1):
```
accuracy 0.737 | balanced_acc 0.715 (95% CI 0.56-0.83) | macro_f1 0.664
  Normal     precision 0.78 recall 0.88 n=105
  Fatty Liver precision 0.61 recall 0.35 n=40
  Hepatitis  precision 0.50 recall 0.80 n=5
  Cirrhosis  precision 0.71 recall 0.83 n=6
```

Output in `models/blood/`:

| File | What it is |
|---|---|
| `blood_model.joblib` | The model (imputation, scaling and classifier in one saved pipeline) |
| `blood_metrics.json` | Cross-validation and test results |
| `model_card.json` | Provenance (file fingerprint, code version, data fingerprint, library versions), evaluation summary, limitations |

The script **will not overwrite** an existing model: add `--overwrite` to replace it, or `--out-dir <folder>` to write
somewhere else. `--no-augment` trains without SMOTE.

## 6. Get an ultrasound model

There are three options.

**a) Train with an NVIDIA GPU** (a few minutes):
```powershell
python training/train_ultrasound.py
```

**b) Train on a CPU.** This trains only the last layer, so expect lower accuracy. Each epoch took about 6-7 minutes on
our laptop, with up to 15 epochs:
```powershell
python training/train_ultrasound.py --freeze-backbone --workers 0
```

**c) Copy a model trained on another machine.** Put `ultrasound_model.pt` and `ultrasound_metrics.json` into
`models/ultrasound/`, then write its model card from the saved metrics (no training happens):
```powershell
python training/train_ultrasound.py --card-only
```
Without a model card the model still works, but every prediction carries a "no model card" warning.

The first training run downloads the ImageNet starting weights (~45 MB). Output goes to `models/ultrasound/`: the
model, its metrics, its model card and two figures (`ultrasound_curves.png`, `ultrasound_confusion_test.png`).
`--overwrite` replaces an existing model.

| Option | When to use it |
|---|---|
| `--batch-size 16` | "CUDA out of memory" |
| `--workers 0` | Errors or freezing while loading data on Windows |
| `--epochs 25` | Allow longer training |
| `--no-amp` | Loss shows `nan` |

`.pt` files are git-ignored because they are large. The blood model, model cards and metrics are small enough to
commit.

## 7. Start the app

```powershell
python -m uvicorn backend.app.main:app
```

| Address | What |
|---|---|
| http://127.0.0.1:8000 | Web page |
| http://127.0.0.1:8000/docs | Interactive API documentation (try every endpoint in the browser) |
| http://127.0.0.1:8000/api/health | Which models loaded, and why one did not |

The terminal prints one line per request: method, path, status and time. Blood values and images are never
logged. Stop the server with **Ctrl+C**.

Useful variations:
- Another port: `python -m uvicorn backend.app.main:app --port 8080`
- Auto-reload while editing code: add `--reload`

Models load once at start-up. After training or copying a model, **restart the server**.

## 8. Use the web page

1. **Model status** (top right): a green dot means ready; red means unavailable. Hover the label to see the reason.
2. **Blood values:** type each value and pick its unit. The list shows the unit the model was trained on (marked
   *model unit*) plus the accepted alternatives: albumin g/L or g/dL; ALP/ALT/AST U/L, IU/L or µkat/L; bilirubin
   µmol/L or mg/dL. Values are converted for you. Leave a field empty if it was not measured; at most one may be
   empty.
3. **Ultrasound image:** choose or drag in a PNG, JPEG or BMP (up to 10 MB). Then set **Image type**:
   - *Full ultrasound frame* (default): for an image straight from a scanner. The app applies the same cropping as
     the training data.
   - *Already formatted 224×224 dataset image*: for files from `data/dataset/ultrasound/`. They are already cropped,
     and cropping them again would distort them.
4. Press **Analyse**. You can send blood values only, an image only, or both.

### Reading the results

Each model card shows:

| Item | Meaning |
|---|---|
| Status | *valid output*, *input rejected*, *model unavailable*, *model error* or *not provided* |
| Highest-scoring class | The model's top class. **Not a diagnosis** |
| Score bars | Raw model scores that add up to 1. They are **not** probabilities of disease |
| Gap between the top two | How far the top class is ahead. Small gaps mean a fragile ranking. It is not a confidence |
| Warnings | E.g. a missing value was filled in, a value is outside what the model saw in training, units were converted |
| Known limitations | Taken from the model card |
| Saved evaluation results | The test results recorded when the model was trained |

The **consistency check** compares only the two top classes:

| Result | When |
|---|---|
| Same top class | Both say Normal, or both say Cirrhosis |
| Models disagree | One says Normal and the other says Cirrhosis |
| Not directly comparable | Fatty Liver (the blood model has no such class) or Hepatitis (the ultrasound model has no such class) is involved |
| Only one valid result | One model was not given input, failed, or was rejected |
| No valid result | Neither model produced an output |

The check never produces a combined diagnosis. The two models were trained on different patients, and no data exist
to validate combining them.

## 9. Call the API directly (optional)

These examples use `curl.exe`, which ships with Windows 10 and later (on macOS/Linux type `curl`). An example blood
input is in [docs/examples/blood_example.json](docs/examples/blood_example.json).

Blood only:
```powershell
curl.exe -X POST http://127.0.0.1:8000/api/predict/blood -H "Content-Type: application/json" -d "@docs/examples/blood_example.json"
```

Ultrasound only (a dataset file, so `preprocessed_224`):
```powershell
curl.exe -F "file=@data/dataset/ultrasound/Normal/A_a1000.png" -F "input_kind=preprocessed_224" http://127.0.0.1:8000/api/predict/ultrasound
```

Both together. The `<` makes curl send the file's content as the `blood` field:
```powershell
curl.exe -F "blood=<docs/examples/blood_example.json" -F "file=@data/dataset/ultrasound/Normal/A_a1000.png" -F "input_kind=preprocessed_224" http://127.0.0.1:8000/api/predict/combined
```

A blood response looks like this (shortened; real output):
```json
{
  "modality": "blood",
  "status": "ok",
  "model_version": "blood-logreg-smote@385a1ad93a03",
  "predicted_class": "Normal",
  "class_scores": {"Cirrhosis": 0.000596, "Hepatitis": 0.006096, "Normal": 0.993309},
  "score_type": "uncalibrated_model_score",
  "top_margin": 0.987213,
  "warnings": [{"code": "unit_converted", "message": "Some values were converted to the training units: Albumin 4.2 g/dL -> 42 g/L; Bilirubin (total) 0.4 mg/dL -> 6.84 umol/L"}],
  "errors": [],
  "limitations": ["Trained on 463 patients from one public cohort (UCI HCV); ...", "..."],
  "metadata": {"unit_conversions": {}, "imputed_values": {}, "evaluation_summary": {}}
}
```
The combined endpoint returns `{"blood": ..., "ultrasound": ..., "consistency": ..., "disclaimer": ...}`.

Errors share one format. For example, sending only an out-of-range ALT returns HTTP 422:
```json
{"error": {"code": "invalid_input", "message": "Blood input rejected.", "details": [
  {"field": "alt", "code": "outside_technical_range", "message": "ALT (SGPT): 5000 U/L is outside the range accepted when the training data was built (0.5-2000 U/L). ..."},
  {"field": null, "code": "too_many_missing", "message": "4 of 5 values are missing (albumin, alp, ast, bilirubin); at most 1 may be missing."}]}}
```

| HTTP status | Meaning |
|---|---|
| 200 | Success. In the combined endpoint, check each model's `status` |
| 413 | Request too large |
| 422 | Invalid input: details say which field and why |
| 503 | That model is not available (see `/api/health`) |

The full endpoint and field reference is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#api).

## 10. Settings

Defaults live in `src/liverguard/config/settings.py`. Override any of them with an environment variable before
starting the server, for example in PowerShell:
```powershell
$env:LIVERGUARD_MODELS_DIR = "D:\my-models"
```

| Variable | Default | Effect |
|---|---|---|
| `LIVERGUARD_MODELS_DIR` | `models` | Where `blood/` and `ultrasound/` model folders are read from |
| `LIVERGUARD_MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Largest accepted image |
| `LIVERGUARD_BLOOD_MAX_MISSING` | `1` | How many of the 5 blood values may be empty |
| `LIVERGUARD_LOW_MARGIN_THRESHOLD` | `0.2` | Gap below which the consistency check flags "low separation" (display only, not validated) |
| `LIVERGUARD_SERVE_FRONTEND` | `true` | Serve the web page at `/` |
| `LIVERGUARD_CORS_ORIGINS` | (none) | Comma-separated origins, only if the page is hosted elsewhere |
| `LIVERGUARD_LOG_LEVEL` | `INFO` | Log detail |

## 11. Run the tests

```powershell
python -m pytest
```
The tests need no retraining: they build tiny mock models. Tests that need the real trained models or `data/interim`
are skipped automatically when those files are missing. Expect about 3 minutes, ending with a line such as
`110 passed, 1 skipped`.

To check that the saved models reproduce their saved metrics when run through the inference code:
```powershell
python research/evaluation/evaluate_artifacts.py
```
This writes `research/evaluation/results/artifact_check.json`. `matches_saved: true` means the inference
preprocessing equals the training preprocessing.

## 12. Read the results honestly

- Report **balanced accuracy** and **per-class recall**, never plain accuracy alone.
- The blood test set has only 5 Hepatitis and 6 Cirrhosis patients. Blood scores come from a model trained on
  oversampled data, so they are not probabilities of disease.
- Ultrasound: check `per_source` and `external_test` in `models/ultrasound/ultrasound_metrics.json`. The first full
  GPU run scored 0.92 on the internal test but **0.52 (about chance) on the external scanner**. Do not present the
  ultrasound model as working on new scanners.
- The consistency check compares top classes only. It is not a validated combined diagnosis.
- Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/AUDIT.md](docs/AUDIT.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| `py -3.11` not found | Install Python 3.11, or use the version you installed (`py -0` lists them) |
| `No matching distribution found` for torch or a pinned library | Wrong Python version: recreate `.venv` with 3.11 or 3.12 |
| `ModuleNotFoundError: liverguard` or `backend` | Activate `.venv`, run `pip install -e .`, and start commands from the `LiverGuard` folder |
| `uvicorn` is not recognised | Use `python -m uvicorn ...` as shown |
| `... already exists. Use --overwrite` | A trained model is already there. Keep it, or add `--overwrite` |
| Page says "API not reachable" | The server is not running, or it runs on another port |
| Page shows "ultrasound: unavailable" | No `models/ultrasound/ultrasound_model.pt`, or PyTorch is missing. Hover the label for the reason, then restart the server after fixing |
| A new model is not picked up | Restart the server: models load at start-up |
| `address already in use` / port 8000 busy | Add `--port 8080` |
| Image rejected as "would have been excluded from the training data" | The image is blank, too dark, too flat or over-exposed by the dataset's own filter |
| Strange ultrasound result on a dataset PNG | Set *Image type* to *Already formatted 224×224* (`input_kind=preprocessed_224`) |
| `torch.cuda.is_available()` is `False` | Update the NVIDIA driver, run `pip uninstall -y torch torchvision`, then install the CUDA line from step 4 |
| `CUDA out of memory` | `--batch-size 16` (or `8`) |
| Windows: `paging file is too small`, or training freezes at the start | `--workers 0` |

## Optional: rebuild the dataset

You need this only to reproduce the data cleaning. Put these zips in `data/zips/` (they are not in the repository):
`cirrorhsis and normal.zip`, `cirrorhsis blood.zip`, `fatty liver.zip`,
`dataset_liver_bmodes_steatosis_assessment_IJCARS.zip`, `ilpd+indian+liver+patient+dataset.zip`.

```powershell
python data/prep/00_extract_zips.py
python data/prep/01_clean_blood.py
python data/prep/02_build_ultrasound_interim.py --force
python data/prep/03_build_bloodwork.py
python data/prep/04_synthesize_fatty_liver.py
python data/prep/05_augment_bloodwork.py
python data/prep/04_build_ultrasound_final.py --force
python data/prep/06_add_hepatitis_ultrasound.py
```
The order matters: 03 rewrites the bloodwork files from scratch, then 04_synthesize adds the synthetic Fatty Liver rows
and 05 tops up Hepatitis and Cirrhosis training rows with SMOTE. `python run_all.py --rebuild-data` runs the same
sequence and asks for confirmation first.
Scripts 02 and 04_build_ultrasound_final **delete and rebuild** their output folders; the latter rebuilds the tracked
`data/dataset/ultrasound`, **including any files you added there yourself**; step 06 then adds the Hepatitis images
back from `data/external/hepatitis_ultrasound.zip`. Scripts 02 and 04_build_ultrasound_final
refuse to run without `--force` when the output exists, and they check their inputs before deleting anything. Allow
about 5 GB of extra disk space. The cleaning rules are explained in [docs/DATA.md](docs/DATA.md).

## More information

- [README.md](README.md): project overview
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): code structure, output format, API reference
- [docs/DATA.md](docs/DATA.md): datasets, sources, cleaning, known data risks
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): models, evaluation, experiments, limitations
- [docs/AUDIT.md](docs/AUDIT.md): the 2026-12-01 repository audit
- [progress.txt](progress.txt): what is done and what is next
