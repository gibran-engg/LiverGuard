"""Build /dataset/bloodwork/<Class>/ from clean/blood_clean.csv.

- stratified 80/20 train/test split (done BEFORE any statistics are computed)
- missing values imputed with TRAIN medians per feature (rows keep an n_missing column)
- physiologically impossible values already removed by SQL; clinical extremes are KEPT
  (cirrhosis/hepatitis patients really do have very high enzymes) and tamed with log1p
- z-score normalisation fit on TRAIN only; parameters saved to preprocessing.json
"""
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

SRC = str(ROOT / "data" / "interim" / "blood_clean.csv")
OUT = str(ROOT / "data" / "dataset" / "bloodwork")
CLASSES = ["Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"]
FEATS = ["alb", "alp", "alt", "ast", "bil"]   # albumin, ALP, ALT(=SGPT), AST(=SGOT), bilirubin
LOG = ["alp", "alt", "ast", "bil"]            # right-skewed enzymes/bilirubin
CONT = list(FEATS)

df = pd.read_csv(SRC)
df["label"] = df["label"].replace({"Fatty": "Fatty Liver"})
before = len(df)
df = df.drop_duplicates(subset=FEATS + ["label"]).reset_index(drop=True)
print("duplicates removed:", before - len(df))

# split first -> no leakage into medians / scaler
df["split"] = "train"
tr_idx, te_idx = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=42)
df.loc[te_idx, "split"] = "test"
train = df[df.split == "train"]

medians = {f: float(train[f].median()) for f in FEATS}
for f in FEATS:
    df[f] = df[f].fillna(medians[f])

def transform(d):
    x = d[FEATS].copy()
    for f in LOG:
        x[f] = np.log1p(x[f])
    return x
tx = transform(df[df.split == "train"])
mean = {f: float(tx[f].mean()) for f in CONT}
std = {f: float(tx[f].std(ddof=0)) or 1.0 for f in CONT}
norm = transform(df)
for f in CONT:
    norm[f] = (norm[f] - mean[f]) / std[f]

os.makedirs(OUT, exist_ok=True)
for c in CLASSES:
    d = f"{OUT}/{c}"
    os.makedirs(d, exist_ok=True)
    m = df.label == c
    if m.sum() == 0:
        open(f"{d}/README.txt", "w").write(
            f"No '{c}' records exist in any blood dataset we have (UCI HCV / ILPD have no fatty-liver label).\n"
            "This folder is intentionally empty. Nothing was fabricated.\n")
        continue
    cols = ["record_id", "label", "split", "n_missing"]
    df.loc[m, cols + FEATS].to_csv(f"{d}/{c.replace(' ', '_')}_raw_clean.csv", index=False)
    out = pd.concat([df.loc[m, cols], norm[m]], axis=1)
    out.to_csv(f"{d}/{c.replace(' ', '_')}_normalised.csv", index=False)

json.dump(dict(features=FEATS, log1p_features=LOG, standardised_features=CONT,
               train_medians_used_for_imputation=medians, train_mean_after_log=mean, train_std_after_log=std,
               split="stratified 80/20, random_state=42", fit_on="train rows only"),
          open(f"{OUT}/preprocessing.json", "w"), indent=2)
print(df.groupby(["label", "split"]).size().unstack(fill_value=0))
print("NaNs left in normalised:", int(norm.isna().sum().sum()))
