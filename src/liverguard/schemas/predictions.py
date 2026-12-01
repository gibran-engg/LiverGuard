"""Standard output shared by every model, and the consistency report built on top of it.

Deliberately absent: "confidence" and "uncertainty". Neither model has calibration validated on data like the data it
would be used on, so the outputs carry raw `class_scores` plus a `score_type` that says what the numbers are.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PredictionStatus(str, Enum):
    ok = "ok"                          # a valid model output
    rejected_input = "rejected_input"  # the input failed validation; the model was not run
    unavailable = "unavailable"        # no artifact / cannot load / library missing
    error = "error"                    # the model failed while predicting
    not_provided = "not_provided"      # the caller did not supply this modality


class Issue(BaseModel):
    code: str
    message: str
    field: Optional[str] = None


class ModelPrediction(BaseModel):
    modality: Literal["blood", "ultrasound"]
    status: PredictionStatus
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    supported_classes: List[str] = Field(default_factory=list)
    predicted_class: Optional[str] = Field(None, description="Class with the highest score. Not a diagnosis.")
    class_scores: Optional[Dict[str, float]] = Field(
        None, description="Raw model scores (sum to 1). See score_type. Not calibrated probabilities of disease.")
    score_type: Optional[str] = None
    top_margin: Optional[float] = Field(
        None, description="Highest score minus second-highest. A ranking gap, not a confidence.")
    warnings: List[Issue] = Field(default_factory=list)
    errors: List[Issue] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status == PredictionStatus.ok


ConsistencyStatus = Literal["consistent", "disagreement", "not_directly_comparable", "single_modality",
                            "no_valid_prediction"]


class ConsistencyReport(BaseModel):
    method: str
    method_version: str
    status: ConsistencyStatus
    summary: str
    combined_class: Optional[str] = Field(
        None, description="Always null for the rule-based method: it never produces a fused diagnosis.")
    modality_status: Dict[str, PredictionStatus]
    top_classes: Dict[str, Optional[str]] = Field(default_factory=dict)
    flags: List[Issue] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class CombinedResult(BaseModel):
    blood: ModelPrediction
    ultrasound: ModelPrediction
    consistency: ConsistencyReport
    disclaimer: str
