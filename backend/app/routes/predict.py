"""Prediction routes. They only parse the request and call the PredictionService; no ML logic lives here."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from liverguard.errors import InputValidationError
from liverguard.schemas import BloodInput, CombinedResult, ModelPrediction

router = APIRouter(prefix="/predict", tags=["predict"])
InputKind = Literal["raw_scan", "preprocessed_224"]


async def read_upload(request: Request, file: UploadFile) -> bytes:
    limit = request.app.state.settings.max_upload_bytes
    data = await file.read(limit + 1)                  # never read more than the limit into memory
    if len(data) > limit:
        raise InputValidationError("File too large.", [dict(code="file_too_large",
                                   message=f"The file exceeds the limit of {limit} bytes.")])
    return data


@router.post("/blood", response_model=ModelPrediction, summary="Blood model only")
def predict_blood(request: Request, body: BloodInput):
    return request.app.state.service.predict_blood(body)


@router.post("/ultrasound", response_model=ModelPrediction, summary="Ultrasound model only")
async def predict_ultrasound(request: Request, file: UploadFile = File(...), input_kind: InputKind = Form("raw_scan")):
    data = await read_upload(request, file)
    return await run_in_threadpool(request.app.state.service.predict_ultrasound, data, input_kind)


@router.post("/combined", response_model=CombinedResult,
             summary="Both models independently + rule-based consistency report (no fused diagnosis)")
async def predict_combined(request: Request,
                           blood: Optional[str] = Form(None, description="BloodInput as a JSON string"),
                           file: Optional[UploadFile] = File(None), input_kind: InputKind = Form("raw_scan")):
    blood_inp = None
    if blood:
        try:
            blood_inp = BloodInput.model_validate_json(blood)
        except ValidationError as e:
            raise InputValidationError("Blood input is not valid.", [
                dict(code=err["type"], field=".".join(str(x) for x in err["loc"]) or None, message=err["msg"])
                for err in e.errors()]) from None
    data = await read_upload(request, file) if file is not None and file.filename else None
    if blood_inp is None and data is None:
        raise InputValidationError("Nothing to analyse.", [dict(code="no_input",
                                   message="Provide blood values, an ultrasound image, or both.")])
    return await run_in_threadpool(request.app.state.service.predict_combined, blood_inp, data, input_kind)
