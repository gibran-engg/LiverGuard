from __future__ import annotations

from fastapi import APIRouter, Request

from liverguard import DISCLAIMER, __version__
from liverguard.config.constants import BLOOD_FIELDS
from liverguard.preprocessing.blood import TECHNICAL_BOUNDS, supported_units
from liverguard.preprocessing.ultrasound import INPUT_KINDS

router = APIRouter(tags=["meta"])


@router.get("/health", summary="Liveness and model availability")
def health(request: Request):
    svc = request.app.state.service
    models = {m: dict(available=s.available, model_version=s.model_version,
                      reason=None if s.available else (s.load_error.message if s.load_error else "not loaded"))
              for m, s in (("blood", svc.blood), ("ultrasound", svc.ultrasound))}
    return {"status": "ok", "version": __version__, "models": models}


@router.get("/models", summary="Model metadata, evaluation summaries, limitations and accepted inputs")
def models(request: Request):
    svc = request.app.state.service
    s = request.app.state.settings
    return {
        "disclaimer": DISCLAIMER,
        "models": svc.models_info(),
        "blood_inputs": {f: dict(label=d["label"], canonical_unit=d["unit"], units=supported_units()[f],
                                 technical_range=TECHNICAL_BOUNDS[d["key"]]) for f, d in BLOOD_FIELDS.items()},
        "blood_max_missing": s.blood_max_missing,
        "ultrasound_input_kinds": INPUT_KINDS,
        "upload": dict(max_bytes=s.max_upload_bytes, formats=list(s.allowed_image_formats)),
    }
