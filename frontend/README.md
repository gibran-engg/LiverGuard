# frontend

A static page (`index.html`, `styles.css`, `app.js`) with no build step and no dependencies. The backend serves it at
`/`, and it talks only to the JSON API under `/api`; no model logic lives here.

What it shows: a blood-value form with a unit selector per field, an image upload with preview and an "image type"
choice, loading and error states, one card per model (status, highest-scoring class labelled "not a diagnosis", raw
score bars, warnings, errors, limitations, saved evaluation results, model version), the consistency report with
its flags and limitations, and a persistent research disclaimer. Server text is inserted with `textContent` only.

To serve it from somewhere else, set `LIVERGUARD_SERVE_FRONTEND=false` and `LIVERGUARD_CORS_ORIGINS=<origin>`, and
change `API` at the top of `app.js`.
