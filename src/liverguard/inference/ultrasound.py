"""Ultrasound model inference: uploaded image -> dataset formatting -> ResNet18 checkpoint -> temperature-scaled scores.

Reads the checkpoint format written by training/train_ultrasound.py (state_dict, classes, arch, image_size,
pixel_mean, pixel_std, temperature). PyTorch is imported lazily: without it the service reports "unavailable".
"""
from __future__ import annotations

from ..config.constants import ULTRASOUND_CLASSES
from ..errors import InferenceError, ModelUnavailableError
from ..preprocessing import ultrasound as usp
from ..schemas.predictions import Issue, ModelPrediction
from .base import BaseModelService

REQUIRED_KEYS = {"state_dict", "classes", "arch", "image_size", "pixel_mean", "pixel_std", "temperature"}


class UltrasoundModelService(BaseModelService):
    modality = "ultrasound"
    score_type = "softmax_temperature_scaled_on_internal_validation"

    def __init__(self, artifact_path, settings=None):
        super().__init__(artifact_path)
        from ..config.settings import get_settings
        self.settings = settings or get_settings()
        self.net = None
        self.ckpt_meta: dict = {}

    @property
    def supported_classes(self) -> tuple:
        """The loaded checkpoint's own classes (3 for older models, 4 with Hepatitis); all possible ones before load."""
        return tuple(self.ckpt_meta["classes"]) if self.ckpt_meta.get("classes") else ULTRASOUND_CLASSES

    def _load(self) -> None:
        try:
            import torch
            from torch import nn
            from torchvision import models
        except ImportError:
            raise ModelUnavailableError("PyTorch/torchvision is not installed; the ultrasound model cannot run.") \
                from None
        try:
            ck = torch.load(self.artifact_path, map_location="cpu", weights_only=True)   # no arbitrary unpickling
        except Exception as e:  # noqa: BLE001
            raise ModelUnavailableError(f"Ultrasound checkpoint could not be read ({type(e).__name__}).") from None
        if not isinstance(ck, dict) or not REQUIRED_KEYS <= set(ck):
            raise ModelUnavailableError("Ultrasound checkpoint has an unexpected format (expected the dict saved by "
                                        "training/train_ultrasound.py).")
        if ck["arch"] != "resnet18":
            raise ModelUnavailableError(f"Unsupported architecture '{ck['arch']}'.")
        classes = list(ck["classes"])
        if not set(classes) <= set(ULTRASOUND_CLASSES):
            raise ModelUnavailableError(f"Checkpoint has unexpected classes {classes}.")
        temp = float(ck["temperature"])
        if not 0.05 <= temp <= 100:
            raise ModelUnavailableError(f"Implausible temperature {temp} in checkpoint.")
        net = models.resnet18(weights=None)
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, len(classes)))
        try:
            net.load_state_dict(ck["state_dict"], strict=True)
        except RuntimeError as e:
            raise ModelUnavailableError(f"Checkpoint weights do not match the expected network ({str(e)[:200]}).") \
                from None
        net.eval()
        self.net = net
        self.ckpt_meta = dict(classes=classes, image_size=int(ck["image_size"]), pixel_mean=float(ck["pixel_mean"]),
                              pixel_std=float(ck["pixel_std"]), temperature=temp,
                              imagenet_init=ck.get("imagenet_init"), frozen_backbone=ck.get("frozen_backbone"))

    def predict(self, data: bytes, input_kind: str = "raw_scan") -> ModelPrediction:
        self.ensure_loaded()
        s = self.settings
        decoded = usp.decode_image(data, max_bytes=s.max_upload_bytes, max_pixels=s.max_image_pixels,
                                   allowed_formats=s.allowed_image_formats, min_side=s.min_image_side)
        m = self.ckpt_meta
        img = usp.prepare_image(decoded, input_kind, m["image_size"])
        x = usp.to_model_input(img, m["pixel_mean"], m["pixel_std"])
        try:
            import torch
            with torch.no_grad():
                logits = self.net(torch.from_numpy(x).unsqueeze(0))[0] / m["temperature"]
                proba = torch.softmax(logits, dim=0).numpy()
        except Exception as e:  # noqa: BLE001
            raise InferenceError(f"Ultrasound model failed while predicting ({type(e).__name__}).") from None
        scores = {c: float(p) for c, p in zip(m["classes"], proba)}
        warns: list[Issue] = []
        if decoded.original_mode != "L":
            warns.append(Issue(code="converted_to_grayscale",
                               message=f"The {decoded.original_mode} image was converted to grayscale, as in training."))
        meta = dict(input_kind=input_kind, input_kind_description=usp.INPUT_KINDS[input_kind],
                    image=dict(format=decoded.format, width=decoded.width, height=decoded.height,
                               mode=decoded.original_mode),
                    preprocessing=("grayscale -> black-border crop -> dataset inclusion checks -> pad square -> "
                                   "central window (x 22-78%, y 22-90%) -> 224x224 LANCZOS -> normalise"
                                   if input_kind == "raw_scan" else "normalise only (input already 224x224)"),
                    temperature=m["temperature"], frozen_backbone=m["frozen_backbone"],
                    artifact=self.artifact_path.name,
                    score_note="Temperature scaling was fitted on the internal validation split, which shares "
                               "scanners/sources with training. It says nothing about calibration on other scanners.",
                    evaluation_summary=(self.card or {}).get("evaluation_summary"))
        return self.ok_prediction(scores, warns, meta)
