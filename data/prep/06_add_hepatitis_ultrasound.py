"""Step 6: add the Hepatitis ultrasound images to data/dataset/ultrasound (run AFTER 04_build_ultrasound_final.py).

Source: data/external/hepatitis_ultrasound.zip (kept outside data/dataset, so a dataset rebuild cannot delete it).
It holds 23 original images (300x225 JPEG, provenance not documented) and 10 augmented copies of each, made before
this step, i.e. 253 images. ALL 253 are used, as requested by the project owner.

Per image: exactly the dataset formatting of every other class (src/liverguard/preprocessing/ultrasound.format_scan:
grayscale -> black-border crop -> inclusion checks -> pad square -> central window -> 224x224 LANCZOS -> PNG).

Split: GROUP-AWARE. An original and all its augmented copies share one group_id and always land in the same split,
so no test image is a copy of a training image. Groups are shuffled with a fixed seed and split ~5/7 train,
1/7 val, 1/7 test, like the other classes. The splits of the other classes are not touched, and preprocessing.json
(pixel mean/std from the other classes' training images) is left unchanged so existing models stay valid.

Re-running is safe: previous Hepatitis rows and PNGs are replaced; nothing else is changed.
    python data/prep/06_add_hepatitis_ultrasound.py
"""
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from liverguard.preprocessing.ultrasound import format_scan  # noqa: E402

ZIP = ROOT / "data" / "external" / "hepatitis_ultrasound.zip"
OUT = ROOT / "data" / "dataset" / "ultrasound"
LABEL, SOURCE = "Hepatitis", "E_hepatitis_web_300x225"
SEED = 42

if not ZIP.exists():
    sys.exit(f"input missing: {ZIP}. Nothing was changed.")
if not (OUT / "manifest.csv").exists():
    sys.exit(f"input missing: {OUT / 'manifest.csv'} - run 04_build_ultrasound_final.py first. Nothing was changed.")


def original_of(name: str) -> str:
    """'22575.jpg_aug_003.jpeg' and '22575.jpg.jpeg' -> '22575' (the original image the file was made from)."""
    stem = re.sub(r"_aug_\d+$", "", Path(name).stem)
    return re.sub(r"\.(jpe?g|png|bmp)$", "", stem, flags=re.I)


# ---- read and format every source JPEG ----------------------------------------------------------------------------
images = []
with zipfile.ZipFile(ZIP) as z:
    for info in sorted(z.infolist(), key=lambda i: i.filename):
        name = Path(info.filename).name
        if info.is_dir() or not re.search(r"\.jpe?g$", name, re.I):
            continue   # the zip also holds PNG renders of the same images; formatting the JPEGs avoids double counting
        gray = np.asarray(Image.open(io.BytesIO(z.read(info))).convert("L"))
        images.append((name, original_of(name), format_scan(gray)))   # raises if an image fails the inclusion checks
if not images:
    sys.exit(f"no JPEG images found in {ZIP}. Nothing was changed.")

# ---- group-aware split ---------------------------------------------------------------------------------------------
groups = sorted({g for _, g, _ in images})
rng = np.random.default_rng(SEED)
order = list(rng.permutation(groups))
n_hold = max(1, round(len(groups) / 7))
split_of = {g: "val" for g in order[:n_hold]}
split_of.update({g: "test" for g in order[n_hold:2 * n_hold]})
split_of.update({g: "train" for g in order[2 * n_hold:]})

# ---- write PNGs and manifest rows ----------------------------------------------------------------------------------
folder = OUT / LABEL
folder.mkdir(exist_ok=True)
man = pd.read_csv(OUT / "manifest.csv")
for p in man.loc[man.label == LABEL, "path"]:                 # replace a previous run's PNGs
    (OUT / p).unlink(missing_ok=True)
man = man[man.label != LABEL]

rows = []
for name, group, img in images:
    rel = f"{LABEL}/{Path(name).stem.replace('.jpg', '')}.png"
    img.save(OUT / rel)
    rows.append(dict(path=rel, label=LABEL, source=SOURCE, patient_id="", group_id=f"H_{group}",
                     orig=f"{ZIP.relative_to(ROOT).as_posix()}:{name}", split=split_of[group]))
man = pd.concat([man, pd.DataFrame(rows)], ignore_index=True)
man.to_csv(OUT / "manifest.csv", index=False)

(folder / "README.txt").write_text(
    "Hepatitis ultrasound images, added by data/prep/06_add_hepatitis_ultrasound.py from\n"
    "data/external/hepatitis_ultrasound.zip.\n\n"
    f"{len(groups)} original images (300x225 JPEG, one web/teaching source, provenance not documented) plus augmented\n"
    f"copies made before training: {len(images)} images in total. Each PNG is formatted exactly like the other\n"
    "classes. An original and its copies always share one split (group_id H_<original>), so the test split never\n"
    "contains a copy of a training image.\n\n"
    "Caveats: all Hepatitis images come from one source with one image size, so a model can learn to recognise the\n"
    "source instead of the disease; the test split holds only a few originals; and hepatitis is not reliably\n"
    "visible on ultrasound. Treat Hepatitis ultrasound scores as exploratory.\n", encoding="utf-8")

h = pd.DataFrame(rows)
print(f"Hepatitis: {len(images)} images from {len(groups)} originals")
print(h.groupby("split").agg(images=("path", "size"), originals=("group_id", "nunique")).to_string())
print("groups crossing splits:", int((h.groupby("group_id").split.nunique() > 1).sum()))
print("manifest rows:", len(man), "| per label:", man.label.value_counts().to_dict())
