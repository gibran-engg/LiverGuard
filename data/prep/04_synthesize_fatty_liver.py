"""Generate a SYNTHETIC Fatty Liver bloodwork set (no real fatty-liver records exist in our sources).

Values are sampled from published NAFLD patient distributions, not from real patients:
  Zhong et al. 2019, PLoS ONE 14(12):e0225792 (PMC6892526) - 583 ultrasound-diagnosed NAFLD cases,
  median (IQR): albumin 43.1 (40.9-45.2) g/L, ALP 80 (66-93) U/L, ALT 26 (18-43) U/L,
  AST 23 (18-30) U/L, total bilirubin 10.7 (8.4-13.6) umol/L.
Units match our *_raw_clean.csv files. Enzymes/bilirubin are log-normal (median -> mu, IQR/1.349 -> sigma
in log space), albumin is normal. ALT and AST are drawn correlated (r=0.75), as they are in real patients.

Output: dataset/bloodwork/Fatty Liver/Fatty_Liver_.csv (same columns as the other classes).
train_blood.py loads every non-normalised CSV in the class folders, so it is used for training.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "dataset" / "bloodwork" / "Fatty Liver"
N, SEED, FIRST_ID = 200, 42, 616          # existing record_ids end at 615

#            median  q1    q3    log-normal?
SRC = {"alb": (43.1, 40.9, 45.2, False),
       "alp": (80.0, 66.0, 93.0, True),
       "alt": (26.0, 18.0, 43.0, True),
       "ast": (23.0, 18.0, 30.0, True),
       "bil": (10.7, 8.4, 13.6, True)}
FEATS = list(SRC)

corr = np.eye(5)
i, j = FEATS.index("alt"), FEATS.index("ast")
corr[i, j] = corr[j, i] = 0.75
rng = np.random.default_rng(SEED)
z = rng.multivariate_normal(np.zeros(5), corr, size=N)

df = pd.DataFrame({"record_id": range(FIRST_ID, FIRST_ID + N), "label": "Fatty Liver", "n_missing": 0})
split = np.array(["train"] * N, dtype=object)
split[rng.choice(N, N // 5, replace=False)] = "test"
df.insert(2, "split", split)
for k, f in enumerate(FEATS):
    med, q1, q3, is_log = SRC[f]
    if is_log:
        df[f] = np.exp(np.log(med) + z[:, k] * (np.log(q3) - np.log(q1)) / 1.349)
    else:
        df[f] = med + z[:, k] * (q3 - q1) / 1.349
    df[f] = df[f].clip(lower=0.1).round(1)

OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "Fatty_Liver_.csv", index=False)
(OUT / "README.txt").write_text(
    "Fatty_Liver_.csv is SYNTHETIC. No fatty-liver records exist in our blood datasets\n"
    "(UCI HCV / ILPD have no fatty-liver label). Rows are sampled from the published NAFLD distribution in\n"
    "Zhong et al. 2019, PLoS ONE 14(12):e0225792 (583 ultrasound-diagnosed cases). See data/prep/04_synthesize_fatty_liver.py.\n"
    "Not real patients - do not report results on these rows as clinical validation.\n")
print(df[FEATS].describe().round(1).to_string())
print(df.split.value_counts().to_dict())
