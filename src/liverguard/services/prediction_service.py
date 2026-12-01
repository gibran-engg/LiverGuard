"""Orchestration used by the API: run each model independently, turn failures into explicit statuses, add the
consistency report. Holds no ML logic of its own.

Privacy: nothing here logs input values or image content, only statuses.
"""
from __future__ import annotations

import logging

from .. import DISCLAIMER
from ..config.settings import Settings, get_settings
from ..errors import InferenceError, InputValidationError, LiverGuardError, ModelUnavailableError
from ..fusion import get_method
from ..inference.blood import BloodModelService
from ..inference.ultrasound import UltrasoundModelService
from ..schemas.blood import BloodInput
from ..schemas.predictions import CombinedResult, Issue, ModelPrediction, PredictionStatus

log = logging.getLogger("liverguard.service")

_STATUS_FOR = {InputValidationError: PredictionStatus.rejected_input,
               ModelUnavailableError: PredictionStatus.unavailable,
               InferenceError: PredictionStatus.error}


class PredictionService:
    def __init__(self, settings: Settings | None = None, blood: BloodModelService | None = None,
                 ultrasound: UltrasoundModelService | None = None, fusion_method: str = "rule_based_consistency"):
        self.settings = settings or get_settings()
        s = self.settings
        self.blood = blood or BloodModelService(s.blood_model_path, max_missing=s.blood_max_missing)
        self.ultrasound = ultrasound or UltrasoundModelService(s.ultrasound_model_path, settings=s)
        self.fusion = get_method(fusion_method, low_margin_threshold=s.low_margin_threshold)

    def load_models(self) -> dict:
        return {"blood": self.blood.load(), "ultrasound": self.ultrasound.load()}

    def models_info(self) -> dict:
        return {"blood": self.blood.describe(), "ultrasound": self.ultrasound.describe(),
                "fusion": dict(method=self.fusion.name, version=self.fusion.version)}

    # Single-modality calls raise LiverGuardError subclasses; the API maps them to HTTP errors.
    def predict_blood(self, inp: BloodInput) -> ModelPrediction:
        return self.blood.predict(inp)

    def predict_ultrasound(self, data: bytes, input_kind: str = "raw_scan") -> ModelPrediction:
        return self.ultrasound.predict(data, input_kind)

    # The combined call never raises for one modality's failure: each failure becomes a status in the result.
    def _safe(self, service, call, *args) -> ModelPrediction:
        try:
            return call(*args)
        except LiverGuardError as e:
            status = next((v for k, v in _STATUS_FOR.items() if isinstance(e, k)), PredictionStatus.error)
            log.info("%s result: %s", service.modality, status.value)
            errors = [Issue(code=d.get("code", e.code), message=d.get("message", e.message), field=d.get("field"))
                      for d in e.details] or [Issue(code=e.code, message=e.message)]
            return ModelPrediction(modality=service.modality, status=status, model_id=service.model_id,
                                   model_version=service.model_version,
                                   supported_classes=list(service.supported_classes), errors=errors,
                                   limitations=service.limitations if service.available else [])
        except Exception:  # noqa: BLE001 - an unexpected bug must not take down the other modality
            log.exception("%s: unexpected error", service.modality)
            return ModelPrediction(modality=service.modality, status=PredictionStatus.error,
                                   supported_classes=list(service.supported_classes),
                                   errors=[Issue(code="internal_error", message="Unexpected internal error.")])

    def predict_combined(self, blood: BloodInput | None, image: bytes | None,
                         input_kind: str = "raw_scan") -> CombinedResult:
        def missing(svc):
            return ModelPrediction(modality=svc.modality, status=PredictionStatus.not_provided,
                                   supported_classes=list(svc.supported_classes))
        b = self._safe(self.blood, self.predict_blood, blood) if blood is not None else missing(self.blood)
        u = (self._safe(self.ultrasound, self.predict_ultrasound, image, input_kind) if image is not None
             else missing(self.ultrasound))
        return CombinedResult(blood=b, ultrasound=u, consistency=self.fusion.evaluate(b, u), disclaimer=DISCLAIMER)
