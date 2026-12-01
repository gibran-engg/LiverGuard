"""Deterministic ultrasound preprocessing, shared by inference and the dataset build.

`format_scan` reproduces, step for step, the per-image formatting in data/prep/04_build_ultrasound_final.py
(grayscale -> black-border crop -> dataset inclusion checks -> pad square -> central window -> pad -> 224 LANCZOS).
tests/test_ultrasound_preprocessing.py checks it against the stored dataset PNGs, byte for byte.

`to_model_input` reproduces the evaluation transform of training/train_ultrasound.py (ToTensor, Normalize with the
training pixel mean/std, 1 -> 3 channels). There are no augmentations here.

The inclusion checks (blank, too small, dark/low contrast, over-exposed) are the filter that decided which images
entered the dataset. They are technical checks, not a validated image-quality or clinical-suitability assessment.
"""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from ..errors import InputValidationError

SIZE = 224
WINDOW_Y = (0.22, 0.90)     # central tissue window, fractions of the padded square
WINDOW_X = (0.22, 0.78)
ALLOWED_MODES = {"L", "LA", "RGB", "RGBA", "P"}

INPUT_KINDS = {
    "raw_scan": "A full ultrasound frame: the dataset formatting (border crop, central window, resize) is applied.",
    "preprocessed_224": "An image already formatted like data/dataset/ultrasound (224x224); only normalisation is "
                        "applied. Use this to re-run evaluation on dataset files.",
}


@dataclass
class DecodedImage:
    gray: np.ndarray            # uint8 HxW
    format: str
    original_mode: str
    width: int
    height: int


def decode_image(data: bytes, *, max_bytes: int, max_pixels: int, allowed_formats=("PNG", "JPEG", "BMP"),
                 min_side: int = 100) -> DecodedImage:
    if not data:
        raise InputValidationError("Empty upload.", [dict(code="empty_file", message="The uploaded file is empty.")])
    if len(data) > max_bytes:
        raise InputValidationError("File too large.", [dict(code="file_too_large",
                                   message=f"The file is {len(data)} bytes; the limit is {max_bytes}.")])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data))
            fmt = (im.format or "").upper()
            if fmt not in allowed_formats:
                raise InputValidationError("Unsupported image format.", [dict(code="unsupported_format",
                                           message=f"Format '{fmt or 'unknown'}' is not accepted. "
                                                   f"Use {', '.join(allowed_formats)}.")])
            w, h = im.size
            if w * h > max_pixels:
                raise InputValidationError("Image too large.", [dict(code="too_many_pixels",
                                           message=f"{w}x{h} pixels exceeds the limit of {max_pixels}.")])
            if getattr(im, "n_frames", 1) > 1:
                raise InputValidationError("Multi-frame image.", [dict(code="multi_frame",
                                           message="Animated or multi-frame images are not accepted.")])
            if im.mode not in ALLOWED_MODES:
                raise InputValidationError("Unsupported image mode.", [dict(code="unsupported_mode",
                                           message=f"Pixel mode '{im.mode}' is not supported (8-bit images only).")])
            mode = im.mode
            gray = np.asarray(im.convert("L"))
    except InputValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise InputValidationError("Cannot decode image.", [dict(code="undecodable_image",
                                   message=f"The file could not be read as an image ({type(e).__name__}).")]) from None
    except (OSError, ValueError, SyntaxError) as e:   # truncated or corrupt files
        raise InputValidationError("Cannot decode image.", [dict(code="undecodable_image",
                                   message=f"The image data is corrupt or truncated ({type(e).__name__}).")]) from None
    if min(w, h) < min_side:
        raise InputValidationError("Image too small.", [dict(code="image_too_small",
                                   message=f"{w}x{h} is smaller than the minimum side of {min_side} px.")])
    return DecodedImage(gray=gray, format=fmt, original_mode=mode, width=w, height=h)


def crop_box(a: np.ndarray):
    """Bounding box of the non-black area (identical to 04_build_ultrasound_final.py)."""
    m = a > 15
    rows = np.where(m.mean(axis=1) > 0.03)[0]
    cols = np.where(m.mean(axis=0) > 0.03)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


def inclusion_check(c: np.ndarray) -> str | None:
    """The dataset's inclusion filter. Returns the reason an image would have been excluded, or None."""
    if c.shape[0] < 100 or c.shape[1] < 100:
        return "too_small_after_crop"
    if c.std() < 8 or c.mean() < 8:
        return "low_contrast_or_dark"
    if c.mean() > 200:
        return "overexposed"
    return None


def _pad_square(c: np.ndarray) -> np.ndarray:
    s = max(c.shape)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - c.shape[0]) // 2:(s - c.shape[0]) // 2 + c.shape[0],
       (s - c.shape[1]) // 2:(s - c.shape[1]) // 2 + c.shape[1]] = c
    return sq


_REASON_TEXT = {
    "blank": "the image is (almost) entirely black",
    "too_small_after_crop": "the scan area is smaller than 100 px after removing the black border",
    "low_contrast_or_dark": "the scan area is too dark or has too little contrast",
    "overexposed": "the scan area is over-exposed",
}


def format_scan(gray: np.ndarray, size: int = SIZE) -> Image.Image:
    """Raw grayscale frame -> 224x224 image exactly as stored in data/dataset/ultrasound.

    Raises InputValidationError when the dataset build would have excluded the image."""
    box = crop_box(gray)
    reason = "blank" if box is None else None
    if box is not None:
        x0, y0, x1, y1 = box
        c = gray[y0:y1, x0:x1]
        reason = inclusion_check(c)
    if reason:
        raise InputValidationError("Image rejected by the dataset inclusion checks.", [dict(
            code=f"excluded_{reason}",
            message=f"This image would have been excluded from the training data: {_REASON_TEXT[reason]}. "
                    "(Technical check only; it is not an image-quality assessment.)")])
    sq = _pad_square(c)
    s = sq.shape[0]
    t = sq[int(WINDOW_Y[0] * s):int(WINDOW_Y[1] * s), int(WINDOW_X[0] * s):int(WINDOW_X[1] * s)]
    return Image.fromarray(_pad_square(t)).resize((size, size), Image.LANCZOS)


def prepare_image(decoded: DecodedImage, input_kind: str, size: int = SIZE) -> Image.Image:
    if input_kind == "raw_scan":
        return format_scan(decoded.gray, size)
    if input_kind == "preprocessed_224":
        if decoded.gray.shape != (size, size):
            raise InputValidationError("Not a preprocessed image.", [dict(code="wrong_size_for_preprocessed",
                                       message=f"input_kind=preprocessed_224 needs a {size}x{size} image; got "
                                               f"{decoded.width}x{decoded.height}. Use input_kind=raw_scan.")])
        return Image.fromarray(decoded.gray)
    raise InputValidationError("Unknown input_kind.", [dict(code="unknown_input_kind",
                               message=f"input_kind must be one of {list(INPUT_KINDS)}.")])


def to_model_input(img: Image.Image, mean: float, std: float) -> np.ndarray:
    """Equivalent of T.ToTensor() -> T.Normalize([mean], [std]) -> repeat to 3 channels. Returns float32 [3,H,W]."""
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    a = (a - np.float32(mean)) / np.float32(std)
    return np.repeat(a[None, :, :], 3, axis=0)
