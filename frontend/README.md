# frontend

A static page (`index.html`, `styles.css`, `app.js`) with no build step and no JavaScript dependencies (fonts load
from Google Fonts, with system fallbacks when offline). The backend serves it at `/` with `Cache-Control: no-cache`, and
it talks only to the JSON API under `/api`; no model logic lives here.

What it shows:

- **Landing**: hero, live model status in the nav, light/dark theme toggle (remembered per browser), persistent
  research disclaimer, "How it works", live model cards from `/api/models`, and known limitations.
- **Blood values with live input thresholds**: one row per marker with a unit selector and a range gauge. As you type,
  each value is checked against three ranges, all supplied by `/api/models` → `blood_inputs` and converted to the
  selected unit:
  - `technical_range`: outside it the value is shown in red and the API would reject it (submit is blocked);
  - `training_range`: outside it the model extrapolates (amber note);
  - `reference_range`: a typical adult lab interval (`BLOOD_REFERENCE_RANGES` in `src/liverguard/config/constants.py`),
    shown for orientation only and never used by the model.
  If a value only makes sense in another unit (e.g. albumin `4.2` entered as g/L), a "Did you mean 4.2 g/dL?" fix is
  offered. A completeness counter enforces the missing-value limit. Demo presets fill typical, raised and US-unit values.
- **Ultrasound upload**: drag and drop with preview, dimensions, client-side type and size checks, and the image-type
  choice (224×224 files preselect "pre-formatted"). A notice appears when the ultrasound model is not loaded.
- **Report**: progress steps, the consistency verdict (both top classes side by side, flags, limitations), one card per
  model (highest-scoring class labelled "not a diagnosis", animated raw score bars, gap to second, the values the blood
  model actually received after unit conversion or imputation, warnings, errors, saved evaluation with a confidence
  interval, limitations, model version). Copy JSON, print-friendly report, and Ctrl+Enter to run.

Server text is inserted with `textContent` only.

To serve it from somewhere else, set `LIVERGUARD_SERVE_FRONTEND=false` and `LIVERGUARD_CORS_ORIGINS=<origin>`, and
change `API` at the top of `app.js`.
