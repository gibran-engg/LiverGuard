"""Central configuration. Every value can be overridden with an environment variable (LIVERGUARD_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[3]      # src/liverguard/config/settings.py -> project root


def _env(name: str, default):
    raw = os.environ.get(f"LIVERGUARD_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, tuple):
        return tuple(x.strip() for x in raw.split(",") if x.strip())
    return raw


@dataclass(frozen=True)
class Settings:
    project_root: Path = _DEFAULT_ROOT
    models_dir: Path = _DEFAULT_ROOT / "models"
    blood_model_file: str = "blood_model.joblib"
    ultrasound_model_file: str = "ultrasound_model.pt"

    # Upload limits (technical, not clinical)
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    min_image_side: int = 100                 # the dataset filter dropped crops smaller than 100 px
    allowed_image_formats: tuple = ("PNG", "JPEG", "BMP")

    # Blood: how many of the 5 values may be missing before the request is rejected
    blood_max_missing: int = 1

    # Consistency report: top-score gap below which a prediction is flagged as "low separation".
    # A display heuristic chosen by hand; it is NOT validated and NOT a confidence threshold.
    low_margin_threshold: float = 0.2

    # Backend
    serve_frontend: bool = True
    cors_origins: tuple = ()
    log_level: str = "INFO"

    @property
    def blood_model_dir(self) -> Path:
        return self.models_dir / "blood"

    @property
    def ultrasound_model_dir(self) -> Path:
        return self.models_dir / "ultrasound"

    @property
    def blood_model_path(self) -> Path:
        return self.blood_model_dir / self.blood_model_file

    @property
    def ultrasound_model_path(self) -> Path:
        return self.ultrasound_model_dir / self.ultrasound_model_file

    @property
    def frontend_dir(self) -> Path:
        return self.project_root / "frontend"

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(_env("ROOT", str(_DEFAULT_ROOT)))
        base = cls(project_root=root, models_dir=root / "models")
        kw = {}
        for f in base.__dataclass_fields__.values():
            if f.name == "project_root":
                continue
            current = getattr(base, f.name)
            if isinstance(current, Path):
                kw[f.name] = Path(_env(f.name.upper(), str(current)))
            else:
                kw[f.name] = _env(f.name.upper(), current)
        return cls(project_root=root, **kw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
