"""Interface for combining the two model outputs.

A method receives only the standard ModelPrediction objects, never model internals, and returns a ConsistencyReport.
New methods (for example a fusion model validated on genuinely paired data, if such data ever exists) are added by
registering another class: the API and the model services do not change.
"""
from __future__ import annotations

from typing import Protocol

from ..schemas.predictions import ConsistencyReport, ModelPrediction


class FusionMethod(Protocol):
    name: str
    version: str

    def evaluate(self, blood: ModelPrediction, ultrasound: ModelPrediction) -> ConsistencyReport: ...


_REGISTRY: dict[str, type] = {}


def register(cls):
    _REGISTRY[cls.name] = cls
    return cls


def get_method(name: str, **kwargs) -> FusionMethod:
    try:
        return _REGISTRY[name](**kwargs)
    except KeyError:
        raise ValueError(f"Unknown fusion method '{name}'. Available: {sorted(_REGISTRY)}") from None
