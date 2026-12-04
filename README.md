# LiverGuard

Final-year academic research prototype. A user enters five blood values and/or uploads a liver ultrasound image.
Two **independent** models score them, and a transparent rule-based **consistency check** reports whether their
top-ranked classes agree, disagree or cannot be compared. The result is shown in a web UI with every warning and
limitation attached.

> **Research prototype, not a medical device.** The models are trained on small public datasets with known biases
> (see [docs/AUDIT.md](docs/AUDIT.md)). Their outputs are model scores, not diagnoses. No dataset links blood tests and
> ultrasound images of the same patient, so the two models are **never fused into a combined diagnosis**.

**Start here: [RUN_FOR_DUMMIES.md](RUN_FOR_DUMMIES.md)** (plain-English, step by step) or
**[HOW_TO_RUN.md](HOW_TO_RUN.md)** (technical).
Docs: [ARCHITECTURE](docs/ARCHITECTURE.md) · [DATA](docs/DATA.md) · [METHODOLOGY](docs/METHODOLOGY.md) ·
[AUDIT](docs/AUDIT.md) · [SETUP](docs/SETUP.md) · [frontend](frontend/README.md) · [progress.txt](progress.txt)

## Quick start

Windows PowerShell, Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python run_all.py
```

`run_all.py` runs the whole pipeline in order and skips what is already done: it checks the environment, trains the
blood model only if none exists, trains the ultrasound model only if none exists and an NVIDIA GPU is available, runs
the artifact evaluation, then starts the app at http://127.0.0.1:8000 and opens the browser. Useful options:
`--test` (run the test suite, about 6 minutes), `--retrain`, `--train-ultrasound-cpu`, `--no-serve`. The full list is
in [HOW_TO_RUN.md](HOW_TO_RUN.md#one-command-run_allpy).

The individual steps, if you prefer to run them yourself:

```powershell
python training/train_blood.py                          # -> models/blood/ (refuses to overwrite without --overwrite)
python research/evaluation/evaluate_artifacts.py        # re-score saved models, compare with saved metrics
python -m uvicorn backend.app.main:app                  # API + web app at http://127.0.0.1:8000, docs at /docs
python -m pytest
```

## What the models can say

| | Blood model | Ultrasound model |
|---|---|---|
| Input | Albumin, ALP, ALT (SGPT), AST (SGOT), total bilirubin | One B-mode liver image |
| Classes | Normal, Fatty Liver, Hepatitis (C), Cirrhosis | Normal, Fatty Liver, Hepatitis, Cirrhosis |
| Model | Logistic regression (median imputation, log1p, standardisation), SMOTE on training rows | ResNet18 (ImageNet-initialised) |
| Training data | UCI HCV: 463 real patients (420 Normal, 19 Hepatitis, 24 Cirrhosis; Hepatitis and Cirrhosis SMOTE-topped to 200 rows each) + 160 **synthetic** Fatty Liver rows | 1,710 training images: 1,523 from 3 public sources + 187 Hepatitis (17 web originals and their augmented copies) |
| Held-out result | Test n=156: balanced accuracy 0.71 (95% CI 0.56-0.83). Recall: Normal 92/105, Fatty Liver 14/40, Hepatitis 4/5, Cirrhosis 5/6 | Earlier 3-class GPU model: 0.92 internal, **0.52 on another scanner** (reported, not reproduced here). Retrain to get 4-class results |

Read the blood numbers with care:

- **Fatty Liver is synthetic.** No real fatty-liver blood records exist in the sources, so its rows (train and test) are
  sampled from published NAFLD statistics (Zhong et al. 2019). Its test score is not a real-patient result, and fatty
  liver bloodwork overlaps heavily with normal bloodwork, so Normal/Fatty Liver confusion is expected.
- **Hepatitis and Cirrhosis rest on 5 and 6 test patients.** Per-class numbers are highly uncertain.
- Scores are uncalibrated (the classifier was trained on SMOTE-oversampled data) and are not probabilities of disease.

The ultrasound model's internal score is not evidence that it recognises disease. All Fatty Liver images come from one
source, and the model fails on a new scanner.

**Ultrasound Hepatitis is exploratory.** It rests on 23 original images from a single web/teaching source (300×225,
provenance not documented) plus 10 augmented copies of each, 253 images in total, added by
`data/prep/06_add_hepatitis_ultrasound.py` from `data/external/hepatitis_ultrasound.zip`. An original and its copies
always share one split, so the test set never contains a copy of a training image, but the test split holds only 3
originals. Because every Hepatitis image comes from one source, the model can learn that source instead of the disease,
and hepatitis is not reliably visible on ultrasound in any case. Older 3-class ultrasound models still load; the
consistency check then treats a blood Hepatitis result as "not directly comparable". The trained ultrasound checkpoint is not in the repository (`.pt` files
are git-ignored); without it the app runs blood-only and reports the ultrasound model as unavailable. See
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [HOW_TO_RUN.md](HOW_TO_RUN.md), section 6.

## The web app

The backend serves a single-page frontend ([frontend/README.md](frontend/README.md)):

- **Blood values with live input thresholds.** Each marker has a unit selector and a range gauge, and every value is
  checked as you type against three ranges, all converted to the selected unit:
  - the **accepted range** (the plausibility filter used to build the training data): outside it the API rejects the
    value, so the field turns red and the analysis cannot be run;
  - the **training range** (values actually seen in training): outside it the model extrapolates (amber note);
  - a **typical adult reference range**, for orientation only. It is never used by the model.

  A value that only makes sense in another unit (e.g. albumin `4.2` entered as g/L) gets a one-click unit fix.
- **Ultrasound upload** with preview and client-side type and size checks.
- **Report:** consistency verdict with both top classes side by side, raw score bars, the values the blood model
  actually received (after unit conversion or imputation), warnings, saved evaluation results and limitations.
  Copy as JSON or print.

The ranges come from `GET /api/models` (`blood_inputs`), so the UI and the API's validation never disagree.

## Layout

```
run_all.py     one-command pipeline: environment check -> data -> training -> evaluation -> tests -> web app
data/          datasets and the scripts that build them (prep/00..06, sql/; external/ = Hepatitis ultrasound source zip)
training/      train_blood.py, train_ultrasound.py (+ experiments/) -> models/
models/        trained artifacts + model_card.json per model
src/liverguard package: config, schemas, preprocessing, inference, fusion (consistency), services
backend/app/   FastAPI (routes, middleware) + backend/tests
frontend/      static HTML/CSS/JS served by the backend
research/      evaluation scripts (evaluate_artifacts.py -> research/evaluation/results/)
tests/         package tests
docs/          audit, architecture, data, methodology, setup
```
