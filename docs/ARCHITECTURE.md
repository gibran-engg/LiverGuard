# Architecture

LiverGuard is a single-machine research prototype: one Python package, one FastAPI process, and a static web page.
There are no microservices: nothing in the project's scale or requirements needs them.

## Repository layout

```
LiverGuard/
  data/                 data only, no model code (see docs/DATA.md)
    zips/ raw/ interim/   downloads, extracted files, intermediate outputs (git-ignored)
    sql/                  clean_blood.sql
    prep/                 00..04 numbered scripts that build data/dataset (run in order)
    dataset/              FINAL data ("processed"), tracked in git
      ultrasound/           224x224 PNGs + manifest.csv (splits, source, group) + preprocessing.json
      bloodwork/            per-class CSVs (split column) + preprocessing.json
  training/             train_blood.py, train_ultrasound.py -> write artifacts into models/
    experiments/          historical one-off studies and their outputs (kept in place, paths are relative)
  models/               trained artifacts, one folder per model, each with model_card.json
    blood/                blood_model.joblib, blood_metrics.json, model_card.json
    ultrasound/           ultrasound_model.pt, ultrasound_metrics.json, model_card.json, figures
  research/evaluation/  evaluate_artifacts.py: re-scores artifacts through the inference path
  src/liverguard/       the installable package (pip install -e .)
    config/               settings.py (env-overridable), constants.py (classes, features, units)
    schemas/              pydantic models: BloodInput, ModelPrediction, ConsistencyReport, CombinedResult
    preprocessing/        blood.py (units, validation), ultrasound.py (decode, dataset formatting, normalisation)
    inference/            blood.py, ultrasound.py, base.py (shared service behaviour), artifacts.py (model cards)
    fusion/               base.py (method interface + registry), consistency.py (rule-based v1)
    services/             prediction_service.py (runs models independently, builds the combined result)
    errors.py             InputValidationError / ModelUnavailableError / InferenceError
  backend/app/          FastAPI: main.py, routes/ (health, predict), middleware/ (errors, request log)
  backend/tests/        API tests
  frontend/             index.html, styles.css, app.js (talks only to /api)
  tests/                package tests (preprocessing, inference, fusion, service)
  docs/                 AUDIT, ARCHITECTURE, DATA, METHODOLOGY, SETUP
```

`backend/models/` is the old artifact location. It is no longer used; pass `--out-dir backend/models` to the training
scripts only if you need the old layout.

## Dependency direction

```
frontend ──HTTP──> backend/app (routes) ──> liverguard.services ──> liverguard.inference.{blood,ultrasound}
                                                         │                    │
                                                         │                    └─> liverguard.preprocessing
                                                         └─> liverguard.fusion (sees only ModelPrediction)
training/*.py ──> liverguard.inference.artifacts (model cards)     data/prep/04 ≡ liverguard.preprocessing.ultrasound
```

* Inference never imports a training script. Training scripts import the package only to write model cards.
* The fusion module receives `ModelPrediction` objects only, never the models.
* The image formatting in `data/prep/04_build_ultrasound_final.py` is duplicated in
  `liverguard.preprocessing.ultrasound.format_scan`, because 04 deletes and rebuilds the dataset and should not be
  edited lightly. A test (`tests/test_ultrasound_preprocessing.py`) checks byte-for-byte equality against the stored
  PNGs for every source. The normalisation is checked against `train_ultrasound.make_tf(train=False)`.
* The blood preprocessing (imputation, log1p, scaling) lives inside the saved sklearn pipeline, so inference applies
  exactly the fitted training transforms. `preprocessing/blood.py` only converts units and validates.

## Standard model output (`ModelPrediction`)

| Field | Meaning |
|---|---|
| `modality` | `blood` or `ultrasound` |
| `status` | `ok`, `rejected_input`, `unavailable`, `error`, `not_provided` |
| `model_id`, `model_version` | From the model card; version = `<id>@<first 12 hex of artifact sha256>` |
| `supported_classes` | Classes this model can output at all |
| `predicted_class` | Highest-scoring class. **Not a diagnosis.** |
| `class_scores` | Raw scores that sum to 1 |
| `score_type` | `uncalibrated_model_score` (blood) or `softmax_temperature_scaled_on_internal_validation` (ultrasound) |
| `top_margin` | Top score minus second score: a ranking gap, **not** a confidence |
| `warnings`, `errors` | `{code, message, field}` items |
| `limitations` | From the model card |
| `metadata` | Units/conversions, imputed values, preprocessing, saved evaluation summary |

There is deliberately no `confidence` or `uncertainty` field. Blood scores come from a model trained on SMOTE-
oversampled data. Ultrasound temperature scaling was fitted on a validation split that shares sources with training,
and external accuracy is near chance. Neither is a calibrated probability.

## Consistency report (method `rule_based_consistency`, v1)

| Blood top | Ultrasound top | Status |
|---|---|---|
| Normal | Normal | `consistent` |
| Cirrhosis | Cirrhosis | `consistent` |
| Normal | Cirrhosis (or the reverse) | `disagreement` |
| anything | Fatty Liver | `not_directly_comparable` (no blood Fatty Liver class) |
| Hepatitis | anything | `not_directly_comparable` (no ultrasound Hepatitis class) |
| one modality not `ok` | | `single_modality` |
| neither `ok` | | `no_valid_prediction` |

Flags: `low_separation` (top margin < `LIVERGUARD_LOW_MARGIN_THRESHOLD`, default 0.2, a hand-picked display
heuristic), `has_warnings`, and `<modality>_<status>` for each failed modality, with its error messages.
`combined_class` is always `null`. Scores are never multiplied, averaged or otherwise combined. To add a method,
implement `evaluate(blood, ultrasound) -> ConsistencyReport`, decorate the class with `@register`, and select it in
`PredictionService(fusion_method=...)`. The API does not change.

Why no trained fusion: there is no dataset in which the same patient has both modalities. A fusion rule fitted or
"validated" on randomly paired records assumes the modalities are independent given the class, which guarantees an
apparent gain by construction. Such numbers would be misleading, so none are produced.

## API

| Method & path | Body | Success | Errors |
|---|---|---|---|
| `GET /api/health` | | model availability | |
| `GET /api/models` | | model cards, accepted units and ranges, input kinds, limits | |
| `POST /api/predict/blood` | JSON `BloodInput` | `ModelPrediction` | 422 invalid input, 503 model unavailable |
| `POST /api/predict/ultrasound` | multipart `file`, `input_kind` | `ModelPrediction` | 422, 413, 503 |
| `POST /api/predict/combined` | multipart `blood` (JSON string, optional), `file` (optional), `input_kind` | `CombinedResult` | 422 if neither is given; per-modality failures are returned as statuses inside the 200 response |

Interactive docs: `http://127.0.0.1:8000/docs`. Error body: `{"error": {"code", "message", "details": [...]}}`.

`BloodInput` example: `{"albumin": {"value": 3.3, "unit": "g/dL"}, "alp": {"value": null}, "alt": {"value": 23},
"ast": {"value": 25}, "bilirubin": {"value": 0.4, "unit": "mg/dL"}}`. A missing unit means the training unit.

`input_kind`: `raw_scan` (a full frame: the dataset formatting is applied) or `preprocessed_224` (a file from
`data/dataset/ultrasound`, already formatted). Sending a dataset file as `raw_scan` would crop it twice.

### Validation rules (technical, not clinical)

* Blood units: albumin g/L or g/dL; ALP/ALT/AST U/L, IU/L or ukat/L; bilirubin umol/L or mg/dL (factor 17.1).
* Blood values outside the plausibility filter used to build the training data (`data/sql/clean_blood.sql`) are
  rejected. Values inside that filter but outside the training min/max get an `outside_training_range` warning.
* At most `LIVERGUARD_BLOOD_MAX_MISSING` (default 1) of the 5 values may be missing. Missing values are imputed by
  the saved pipeline, and a warning names the value used.
* Images: PNG/JPEG/BMP, 8-bit, single frame, at most 10 MB and 40 Mpx, at least 100 px per side. The file's bytes
  are checked, not its declared content type. Images that the dataset build would have excluded (blank, tiny scan
  area, dark/flat, over-exposed) are rejected with the reason. These checks are not an image-quality assessment.

## Configuration

`src/liverguard/config/settings.py`. Any field can be overridden with `LIVERGUARD_<FIELD>`, e.g.
`LIVERGUARD_MODELS_DIR`, `LIVERGUARD_MAX_UPLOAD_BYTES`, `LIVERGUARD_BLOOD_MAX_MISSING`,
`LIVERGUARD_LOW_MARGIN_THRESHOLD`, `LIVERGUARD_SERVE_FRONTEND`, `LIVERGUARD_CORS_ORIGINS` (comma-separated),
`LIVERGUARD_LOG_LEVEL`.

## Model loading and failure handling

Models load once at API start-up. A missing or broken artifact never stops the server: that model reports
`unavailable` (with the reason in `/api/health`), and the other model keeps working. Loading is defensive:

* Ultrasound checkpoints are read with `torch.load(weights_only=True)`, so no arbitrary code runs.
* The blood artifact is a joblib pickle. **Only load artifacts you produced yourself**; paths come from configuration,
  never from requests.
* The model card's sha256 is checked against the artifact; a mismatch is reported as a warning on every prediction.
* A scikit-learn version different from the training one is reported as a warning.

## Privacy

* Blood values and images are processed in memory and never logged or deliberately stored. (The web framework
  spools uploads larger than 1 MB to a temporary file during the request and deletes it afterwards.) The request
  log records method, path, status, duration and a request id only.
* Validation errors never echo the submitted values back.
* There are no user accounts and no database. Nothing is stored between requests.
