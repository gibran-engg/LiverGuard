# backend

FastAPI application. Routes only parse requests and call `liverguard.services.PredictionService`; the ML code lives
in `src/liverguard/`.

```
app/main.py              create_app(): settings, model loading at start-up, middleware, routes, static frontend
app/routes/health.py     GET /api/health, GET /api/models
app/routes/predict.py    POST /api/predict/{blood,ultrasound,combined}
app/middleware/          uniform error responses; request log (no bodies, no values) + body-size limit
tests/                   API tests (mock models, no retraining)
```

Run from the project root: `uvicorn backend.app.main:app` → http://127.0.0.1:8000 (UI) and `/docs` (OpenAPI).
Models are read from `models/` (override with `LIVERGUARD_MODELS_DIR`). The old `backend/models/` folder is unused.
Endpoint and schema reference: [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#api).
