"""Top up Hepatitis and Cirrhosis in their *_raw_clean.csv files to 200 TRAINING rows each (SMOTE).

New rows interpolate between a real training patient and one of its 5 nearest same-class training neighbours,
in the model's own feature space (log1p on ALP/ALT/AST/bilirubin, then z-score with preprocessing.json).
- Only split == "train" rows are used as sources and only "train" rows are added: test rows stay real patients.
- Synthetic rows have record_id >= SYNTHETIC_ID_START (real UCI ids are 1-615), n_missing 0.
- Idempotent: rows with synthetic ids are dropped and regenerated on every run.
- Run AFTER 03_build_bloodwork.py (which rewrites these files from scratch).
The matching *_normalised.csv files get the same rows so the two copies stay in sync.
"""
import json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "dataset" / "bloodwork"
SYNTHETIC_ID_START = 100_000          # keep in sync with training/train_blood.py
TARGET, K, SEED = 200, 5, 42
CLASSES = {"Hepatitis": SYNTHETIC_ID_START, "Cirrhosis": SYNTHETIC_ID_START + 10_000}

prep = json.loads((DATA / "preprocessing.json").read_text())
FEATS, LOG = prep["features"], prep["log1p_features"]
MEAN, STD = prep["train_mean_after_log"], prep["train_std_after_log"]


def to_z(x: pd.DataFrame) -> pd.DataFrame:
    z = x[FEATS].astype(float).copy()
    for f in LOG:
        z[f] = np.log1p(z[f])
    return (z - pd.Series(MEAN)) / pd.Series(STD)


def from_z(z: pd.DataFrame) -> pd.DataFrame:
    x = z * pd.Series(STD) + pd.Series(MEAN)
    for f in LOG:
        x[f] = np.expm1(x[f])
    return x


rng = np.random.default_rng(SEED)
for cls, first_id in CLASSES.items():
    raw_p = DATA / cls / f"{cls}_raw_clean.csv"
    norm_p = DATA / cls / f"{cls}_normalised.csv"
    raw = pd.read_csv(raw_p)
    raw = raw[raw.record_id < SYNTHETIC_ID_START]
    norm = pd.read_csv(norm_p)
    norm = norm[norm.record_id < SYNTHETIC_ID_START]

    src = raw[raw.split == "train"].reset_index(drop=True)
    M = to_z(src)[FEATS].to_numpy()
    n = max(TARGET - len(src), 0)
    nb = NearestNeighbors(n_neighbors=K + 1).fit(M).kneighbors(M, return_distance=False)[:, 1:]
    i = rng.integers(0, len(M), n)
    j = nb[i, rng.integers(0, K, n)]
    Znew = M[i] + rng.random((n, 1)) * (M[j] - M[i])

    new = from_z(pd.DataFrame(Znew, columns=FEATS)).clip(lower=0.1).round(1)
    meta = pd.DataFrame({"record_id": range(first_id, first_id + n), "label": cls, "split": "train", "n_missing": 0})
    new_raw = pd.concat([meta, new], axis=1)
    new_norm = pd.concat([meta, to_z(new_raw)], axis=1)

    pd.concat([raw, new_raw], ignore_index=True).to_csv(raw_p, index=False)
    pd.concat([norm, new_norm], ignore_index=True).to_csv(norm_p, index=False)
    (DATA / cls / "README.txt").write_text(
        f"{cls}_raw_clean.csv / {cls}_normalised.csv: real UCI HCV patients (record_id < {SYNTHETIC_ID_START}) plus\n"
        f"{n} SYNTHETIC training rows (record_id >= {first_id}) made by data/prep/05_augment_bloodwork.py (SMOTE:\n"
        f"interpolation between two real training patients of this class). All test rows are real patients.\n")
    print(f"{cls}: real train {len(src)}, test {int((raw.split == 'test').sum())}, added {n} synthetic "
          f"-> total {len(raw) + n}")
    print(pd.DataFrame({"real median": src[FEATS].median(), "synthetic median": new.median()}).round(1).T.to_string())
