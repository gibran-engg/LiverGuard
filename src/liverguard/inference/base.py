"""Shared behaviour of the model services: lazy loading, availability status, standard output."""
from __future__ import annotations

import logging
from pathlib import Path

from ..errors import ModelUnavailableError
from ..schemas.predictions import Issue, ModelPrediction, PredictionStatus
from .artifacts import load_model_card, sha256_file, version_string

log = logging.getLogger("liverguard.inference")


class BaseModelService:
    modality: str = ""
    supported_classes: tuple = ()
    score_type: str = ""

    def __init__(self, artifact_path: Path):
        self.artifact_path = Path(artifact_path)
        self.card: dict | None = None
        self.load_warnings: list[str] = []
        self.load_error: ModelUnavailableError | None = None
        self._loaded = False

    # ---- loading -------------------------------------------------------------------------------------------
    def _load(self) -> None:          # implemented by subclasses; raise ModelUnavailableError on failure
        raise NotImplementedError

    def load(self) -> bool:
        """Try to load the artifact. Never raises; the outcome is kept in `available` / `load_error`."""
        self.load_warnings, self.load_error, self._loaded = [], None, False
        try:
            if not self.artifact_path.exists():
                raise ModelUnavailableError(
                    f"No {self.modality} model artifact at {self.artifact_path.name} in {self.artifact_path.parent}.")
            self._load()
            self.card, card_warns = load_model_card(self.artifact_path)
            self.load_warnings += card_warns
            self._loaded = True
            log.info("%s model loaded (%s)", self.modality, self.model_version)
        except ModelUnavailableError as e:
            self.load_error = e
            log.warning("%s model unavailable: %s", self.modality, e.message)
        return self._loaded

    @property
    def available(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        if not self._loaded:
            if self.load_error is None:
                self.load()
            if not self._loaded:
                raise self.load_error

    # ---- metadata ------------------------------------------------------------------------------------------
    @property
    def model_id(self) -> str | None:
        if self.card:
            return self.card.get("model_id")
        return self.artifact_path.stem if self._loaded else None

    @property
    def model_version(self) -> str | None:
        if not self._loaded:
            return None
        if self.card and "artifact_sha256" in self.card and not any("mismatch" in w for w in self.load_warnings):
            return self.card["model_version"]
        return version_string(f"{self.artifact_path.stem}(no-card)", sha256_file(self.artifact_path))

    @property
    def limitations(self) -> list[str]:
        if self.card and self.card.get("limitations"):
            return list(self.card["limitations"])
        return ["No model card: training data, evaluation and limitations of this artifact are undocumented."]

    def describe(self) -> dict:
        d = dict(modality=self.modality, available=self._loaded, model_id=self.model_id,
                 model_version=self.model_version, supported_classes=list(self.supported_classes),
                 score_type=self.score_type, warnings=list(self.load_warnings))
        if self.load_error:
            d["unavailable_reason"] = self.load_error.message
        if self.card:
            for k in ("description", "intended_use", "training_data", "evaluation_summary", "limitations",
                      "created_utc", "code", "libraries"):
                if k in self.card:
                    d[k] = self.card[k]
        return d

    # ---- output helpers ------------------------------------------------------------------------------------
    def _base_warnings(self) -> list[Issue]:
        return [Issue(code="artifact_metadata", message=m) for m in self.load_warnings]

    def ok_prediction(self, scores: dict[str, float], warnings: list[Issue], metadata: dict) -> ModelPrediction:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
        return ModelPrediction(
            modality=self.modality, status=PredictionStatus.ok, model_id=self.model_id,
            model_version=self.model_version, supported_classes=list(self.supported_classes),
            predicted_class=ranked[0][0], class_scores={k: round(float(v), 6) for k, v in scores.items()},
            score_type=self.score_type, top_margin=None if margin is None else round(float(margin), 6),
            warnings=self._base_warnings() + warnings, limitations=self.limitations, metadata=metadata)
