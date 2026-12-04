"""Build /dataset/ultrasound/<Class>/ from clean/ultrasound (already de-duplicated + grouped).

Per image: grayscale -> crop black border -> pad to square -> resize 224x224 -> lossless PNG.
Quality outliers removed: near-blank, over-exposed, or tiny-after-crop images.
Split: group-aware (near-duplicates / same patient stay together). Byra (patient-level) = external test.
"""
import os, json, shutil, sys
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

SRC = str(ROOT / "data" / "interim" / "ultrasound")
OUT = str(ROOT / "data" / "dataset" / "ultrasound")
SIZE = 224
CLASSES = ["Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"]
# Safety guard (added 2026-12-01): this script DELETES data/dataset/ultrasound (tracked in git) before rebuilding it.
# Check the inputs first, and require --force when the output already exists.
if not os.path.isfile(f"{SRC}/manifest.csv"):
    sys.exit(f"input missing: {SRC}/manifest.csv - run 02_build_ultrasound_interim.py first. Nothing was deleted.")
if os.path.isdir(OUT) and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists and would be deleted and rebuilt. Re-run with --force to do that. Nothing was deleted.")
# NOTE: the per-image formatting below is duplicated in src/liverguard/preprocessing/ultrasound.py for inference;
# tests/test_ultrasound_preprocessing.py checks that both produce identical PNGs. Change both together.
shutil.rmtree(OUT, ignore_errors=True)
man = pd.read_csv(f"{SRC}/manifest.csv")
man["label"] = man["label"].replace({"Fatty": "Fatty Liver"})

def crop_box(a):
    m = a > 15
    rows = np.where(m.mean(axis=1) > 0.03)[0]
    cols = np.where(m.mean(axis=0) > 0.03)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1

recs, dropped = [], []
for _, r in man.iterrows():
    a = np.asarray(Image.open(f"{SRC}/{r['path']}").convert("L"))
    box = crop_box(a)
    if box is None:
        dropped.append((r["path"], "blank")); continue
    x0, y0, x1, y1 = box
    c = a[y0:y1, x0:x1]
    if c.shape[0] < 100 or c.shape[1] < 100:
        dropped.append((r["path"], "too_small_after_crop")); continue
    if c.std() < 8 or c.mean() < 8:
        dropped.append((r["path"], "low_contrast_or_dark")); continue
    if c.mean() > 200:
        dropped.append((r["path"], "overexposed")); continue
    s = max(c.shape)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - c.shape[0]) // 2:(s - c.shape[0]) // 2 + c.shape[0],
       (s - c.shape[1]) // 2:(s - c.shape[1]) // 2 + c.shape[1]] = c
    # central tissue window: removes burned-in text / scanner UI / scale bars (source shortcut + patient names)
    t = sq[int(.22 * s):int(.90 * s), int(.22 * s):int(.78 * s)]
    s2 = max(t.shape)
    sq2 = np.zeros((s2, s2), np.uint8)
    sq2[(s2 - t.shape[0]) // 2:(s2 - t.shape[0]) // 2 + t.shape[0],
        (s2 - t.shape[1]) // 2:(s2 - t.shape[1]) // 2 + t.shape[1]] = t
    img = Image.fromarray(sq2).resize((SIZE, SIZE), Image.LANCZOS)
    recs.append((r, img))

df = pd.DataFrame([dict(label=r["label"], source=r["source"], patient_id=r["patient_id"],
                        group_id=r["group_id"], orig=r["path"]) for r, _ in recs])
# ---- splits ----
df["split"] = "external_test"
mask = df.source != "D_byra_patientlevel"
sub = df[mask]
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
folds = list(sgkf.split(sub, sub["label"], sub["group_id"]))
sub_split = pd.Series("train", index=sub.index)
sub_split.iloc[folds[0][1]] = "val"
sub_split.iloc[folds[1][1]] = "test"
df.loc[mask, "split"] = sub_split

for c in CLASSES:
    os.makedirs(f"{OUT}/{c}", exist_ok=True)
paths = []
for (r, img), (_, d) in zip(recs, df.iterrows()):
    stem = os.path.splitext(os.path.basename(r["path"]))[0]
    rel = f"{d['label']}/{stem}.png"
    img.save(f"{OUT}/{rel}")
    paths.append(rel)
df.insert(0, "path", paths)
df.to_csv(f"{OUT}/manifest.csv", index=False)
pd.DataFrame(dropped, columns=["path", "reason"]).to_csv(f"{OUT}/dropped_quality.csv", index=False)
open(f"{OUT}/Hepatitis/README.txt", "w").write(
    "None of the source datasets above has hepatitis ultrasound images. Hepatitis images come from\n"
    "data/external/hepatitis_ultrasound.zip and are added by data/prep/06_add_hepatitis_ultrasound.py.\n")

# train-only pixel stats for normalisation at load time
tr = np.stack([np.asarray(img, np.float32) / 255 for (r, img), s in zip(recs, df.split) if s == "train"])
json.dump(dict(image_size=SIZE, channels=1, pixel_mean=float(tr.mean()), pixel_std=float(tr.std()),
               format="grayscale PNG, black-border crop, pad to square, central tissue window (x .22-.78, y .22-.90) to remove text overlays, pad, resize 224 LANCZOS",
               split="group-aware StratifiedGroupKFold(7): 5 folds train, 1 val, 1 test; Byra patients = external_test"),
          open(f"{OUT}/preprocessing.json", "w"), indent=2)
print("kept", len(df), "dropped", len(dropped), pd.Series([d[1] for d in dropped]).value_counts().to_dict())
print(df.groupby(["label", "split"]).size().unstack(fill_value=0))
print("groups crossing splits:", int((df.groupby("group_id").split.nunique() > 1).sum()))
