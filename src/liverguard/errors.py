"""Domain errors. Routes and services map these to HTTP responses or to a per-modality status."""
from __future__ import annotations


class LiverGuardError(Exception):
    code = "liverguard_error"

    def __init__(self, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []


class InputValidationError(LiverGuardError):
    """The input cannot be processed (missing, malformed, out of the technical range, undecodable image...)."""
    code = "invalid_input"


class ModelUnavailableError(LiverGuardError):
    """The model artifact is missing, cannot be loaded, or a required library is not installed."""
    code = "model_unavailable"


class InferenceError(LiverGuardError):
    """The model was loaded but failed while predicting."""
    code = "inference_error"
