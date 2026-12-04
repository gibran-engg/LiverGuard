import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import DATASET_US, INTERIM_US, needs_torch, png_bytes, synthetic_scan
from liverguard.errors import InputValidationError
from liverguard.preprocessing import ultrasound as usp

LIMITS = dict(max_bytes=10_000_000, max_pixels=40_000_000, min_side=100)


def codes(exc):
    return [d["code"] for d in exc.value.details]


# ---- parity with the dataset build -------------------------------------------------------------------------------
@pytest.mark.skipif(not (INTERIM_US / "manifest.csv").exists(), reason="data/interim not present (git-ignored)")
def test_format_scan_reproduces_dataset_pngs_exactly():
    """Inference preprocessing must equal data/prep/04 for every source: compare against the stored PNGs."""
    man = pd.read_csv(DATASET_US / "manifest.csv")
    man = man[man.label != "Hepatitis"]              # Hepatitis comes from a zip, not data/interim: tested below
    sample = man.sample(frac=1, random_state=0).groupby(["source", "label"]).head(8)   # 8 per source x class
    assert sample.source.nunique() == 4
    for _, r in sample.iterrows():
        raw = np.asarray(Image.open(INTERIM_US / r.orig).convert("L"))
        ours = np.asarray(usp.format_scan(raw))
        stored = np.asarray(Image.open(DATASET_US / r.path).convert("L"))
        assert np.array_equal(ours, stored), r.path


HEP_ZIP = DATASET_US.parents[1] / "external" / "hepatitis_ultrasound.zip"


@pytest.mark.skipif(not HEP_ZIP.exists(), reason="data/external/hepatitis_ultrasound.zip not present")
def test_hepatitis_pngs_match_format_scan_and_splits_are_grouped():
    """data/prep/06: every Hepatitis PNG is format_scan(source JPEG), and no original crosses splits."""
    import zipfile
    man = pd.read_csv(DATASET_US / "manifest.csv")
    hep = man[man.label == "Hepatitis"]
    assert len(hep) > 0
    assert (hep.groupby("group_id").split.nunique() == 1).all()          # copies of one original share a split
    assert set(hep.split) == {"train", "val", "test"}
    with zipfile.ZipFile(HEP_ZIP) as z:
        for _, r in hep.sample(12, random_state=0).iterrows():
            member = next(n for n in z.namelist() if n.endswith("/" + r.orig.split(":", 1)[1]))
            raw = np.asarray(Image.open(io.BytesIO(z.read(member))).convert("L"))
            stored = np.asarray(Image.open(DATASET_US / r.path).convert("L"))
            assert np.array_equal(np.asarray(usp.format_scan(raw)), stored), r.path


@pytest.mark.skipif(not (INTERIM_US / "manifest.csv").exists(), reason="data/interim not present (git-ignored)")
def test_dropped_images_are_rejected_at_inference():
    dropped = pd.read_csv(DATASET_US / "dropped_quality.csv")
    for p in dropped.path.head(5):
        raw = np.asarray(Image.open(INTERIM_US / p).convert("L"))
        with pytest.raises(InputValidationError) as e:
            usp.format_scan(raw)
        assert codes(e) == ["excluded_low_contrast_or_dark"]


@needs_torch
def test_model_input_matches_training_eval_transform():
    """to_model_input must equal make_tf(train=False) from training/train_ultrasound.py."""
    import importlib.util, sys
    from conftest import ROOT
    spec = importlib.util.spec_from_file_location("train_us", ROOT / "training" / "train_ultrasound.py")
    mod = importlib.util.module_from_spec(spec)
    sys.argv, argv = ["x"], sys.argv
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    img = usp.format_scan(synthetic_scan())
    ref = mod.make_tf(0.122, 0.132, train=False)(img).numpy()
    ours = usp.to_model_input(img, 0.122, 0.132)
    assert ours.shape == ref.shape == (3, 224, 224)
    assert np.allclose(ours, ref, atol=1e-6)


def test_format_scan_is_deterministic_and_224():
    a = synthetic_scan()
    x, y = usp.format_scan(a), usp.format_scan(a.copy())
    assert x.size == (224, 224) and x.mode == "L"
    assert np.array_equal(np.asarray(x), np.asarray(y))


# ---- decoding / validation ---------------------------------------------------------------------------------------
def test_decode_png_and_jpeg():
    a = synthetic_scan()
    for fmt in ("PNG", "JPEG", "BMP"):
        d = usp.decode_image(png_bytes(a, fmt), **LIMITS)
        assert d.format == fmt and d.gray.shape == a.shape


def test_rgb_converted_to_gray():
    rgb = np.stack([synthetic_scan()] * 3, axis=-1)
    d = usp.decode_image(png_bytes(rgb), **LIMITS)
    assert d.original_mode == "RGB" and d.gray.ndim == 2


@pytest.mark.parametrize("data,code", [
    (b"", "empty_file"),
    (b"definitely not an image", "undecodable_image"),
])
def test_bad_bytes(data, code):
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(data, **LIMITS)
    assert codes(e) == [code]


def test_truncated_png():
    data = png_bytes(synthetic_scan())
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(data[: len(data) // 2], **LIMITS)
    assert codes(e) == ["undecodable_image"]


def test_file_too_large():
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(png_bytes(synthetic_scan()), max_bytes=100, max_pixels=10**8)
    assert codes(e) == ["file_too_large"]


def test_too_many_pixels():
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(png_bytes(synthetic_scan()), max_bytes=10**8, max_pixels=1000)
    assert codes(e) == ["too_many_pixels"]


def test_unsupported_format_gif():
    buf = io.BytesIO()
    Image.fromarray(synthetic_scan()).save(buf, format="GIF")
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(buf.getvalue(), **LIMITS)
    assert codes(e) == ["unsupported_format"]


def test_16bit_mode_rejected():
    a = (synthetic_scan().astype(np.uint16) * 200)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(buf.getvalue(), **LIMITS)
    assert codes(e) == ["unsupported_mode"]


def test_too_small():
    with pytest.raises(InputValidationError) as e:
        usp.decode_image(png_bytes(np.full((50, 50), 100, np.uint8)), **LIMITS)
    assert codes(e) == ["image_too_small"]


@pytest.mark.parametrize("arr,code", [
    (np.zeros((300, 300), np.uint8), "excluded_blank"),
    (np.full((300, 300), 250, np.uint8), "excluded_low_contrast_or_dark"),     # flat: std < 8
])
def test_dataset_inclusion_checks(arr, code):
    with pytest.raises(InputValidationError) as e:
        usp.format_scan(arr)
    assert codes(e) == [code]


def test_overexposed_rejected():
    rng = np.random.default_rng(0)
    arr = rng.integers(190, 256, (300, 300), dtype=np.uint8)
    with pytest.raises(InputValidationError) as e:
        usp.format_scan(arr)
    assert codes(e) == ["excluded_overexposed"]


def test_preprocessed_kind_needs_224():
    d = usp.decode_image(png_bytes(synthetic_scan()), **LIMITS)
    with pytest.raises(InputValidationError) as e:
        usp.prepare_image(d, "preprocessed_224")
    assert codes(e) == ["wrong_size_for_preprocessed"]
    d224 = usp.decode_image(png_bytes(np.full((224, 224), 90, np.uint8)), **LIMITS)
    assert usp.prepare_image(d224, "preprocessed_224").size == (224, 224)
    with pytest.raises(InputValidationError):
        usp.prepare_image(d224, "something_else")
