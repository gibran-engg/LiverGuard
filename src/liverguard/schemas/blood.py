from __future__ import annotations

from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class BloodMeasurement(BaseModel):
    """One lab value. `value: null` means "not measured". `unit` defaults to the canonical training unit."""
    model_config = ConfigDict(extra="forbid")
    value: Optional[FiniteFloat] = None
    unit: Optional[str] = Field(default=None, max_length=16)


class BloodInput(BaseModel):
    """The five blood measurements. A field that is omitted counts as missing."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "albumin": {"value": 42.0, "unit": "g/L"}, "alp": {"value": 66.0, "unit": "U/L"},
        "alt": {"value": 23.0, "unit": "U/L"}, "ast": {"value": 25.0, "unit": "U/L"},
        "bilirubin": {"value": 7.0, "unit": "umol/L"}}})
    albumin: Optional[BloodMeasurement] = None
    alp: Optional[BloodMeasurement] = None
    alt: Optional[BloodMeasurement] = None
    ast: Optional[BloodMeasurement] = None
    bilirubin: Optional[BloodMeasurement] = None
