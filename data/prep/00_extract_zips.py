"""Step 0: extract the downloaded zips from data/zips into data/raw (skips folders already extracted).

SMC-LUD (HCC vs Hemangioma tumours) and UCI 'hepatitis' (survival outcome) are NOT extracted:
they contain no usable diagnosis labels for our classes.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIPS, RAW = ROOT / "data" / "zips", ROOT / "data" / "raw"
MAP = {
    "cirrorhsis and normal.zip": "fibrosis_us",                  # F0..F4 ultrasound (we use F0, F4)
    "cirrorhsis blood.zip": "hcv_a",                             # UCI HCV blood
    "fatty liver.zip": "fatty_us",                               # BEHSOF NAFLD / non-NAFLD ultrasound
    "dataset_liver_bmodes_steatosis_assessment_IJCARS.zip": "byra_mat",  # patient-level steatosis ultrasound
    "ilpd+indian+liver+patient+dataset.zip": "ilpd",             # optional binary blood set
}
for name, folder in MAP.items():
    dst = RAW / folder
    if dst.exists() and any(dst.iterdir()):
        print("skip (already extracted):", folder)
        continue
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIPS / name) as z:
        z.extractall(dst)          # zipfile strips absolute paths / '..' components
    print("extracted:", folder)
