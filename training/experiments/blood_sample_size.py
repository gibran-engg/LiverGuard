"""Empirical sample-size study for the 5-feature blood model (real data only, nothing synthetic).

Each repeat: hold out 5 Hepatitis + 5 Cirrhosis + 50 Normal as a test set; from the remaining pool
train on a class-balanced subsample of n records per class (n = 4..19). Score = balanced accuracy and
per-class recall. Preprocessing (impute, log, scale) lives inside the pipeline -> no leakage.
"""
import numpy as np, pandas as pd, warnings
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore")

FEATS = ["alb", "alp", "alt", "ast", "bil"]
df = pd.read_csv(ROOT / "data" / "interim" / "blood_clean.csv")
df = df.drop_duplicates(subset=FEATS + ["label"])
X_all, y_all = df[FEATS].copy(), df["label"].values
LOGI = [FEATS.index(f) for f in ("alp", "alt", "ast", "bil")]

def logt(a):
    a = np.array(a, dtype=float)
    a[:, LOGI] = np.log1p(a[:, LOGI])
    return a

def model(kind):
    clf = (LogisticRegression(max_iter=2000, class_weight="balanced") if kind == "LogReg"
           else RandomForestClassifier(100, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=1))
    return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(logt), StandardScaler(), clf)

counts = df.label.value_counts().to_dict()
print("records after dedup on 5 features:", counts)
CL = ["Normal", "Hepatitis", "Cirrhosis"]
rng = np.random.default_rng(0)
NS = [4, 6, 8, 10, 12, 15, min(19, counts["Hepatitis"] - 5)]
REPS = 150
res = []
for rep in range(REPS):
    test_idx, pool = [], {}
    for c, k in (("Normal", 50), ("Hepatitis", 5), ("Cirrhosis", 5)):
        idx = rng.permutation(np.where(y_all == c)[0])
        test_idx += list(idx[:k]); pool[c] = idx[k:]
    for n in NS:
        tr = np.concatenate([pool[c][:n] for c in CL])
        for kind in ("LogReg", "RandomForest"):
            m = model(kind).fit(X_all.iloc[tr], y_all[tr])
            p = m.predict(X_all.iloc[test_idx])
            yt = y_all[test_idx]
            rec = recall_score(yt, p, labels=CL, average=None, zero_division=0)
            res.append(dict(n=n, model=kind, bal_acc=rec.mean(), **{f"rec_{c}": r for c, r in zip(CL, rec)}))
    # baseline: all remaining data, class-weighted, imbalanced
    tr = np.concatenate([pool[c] for c in CL])
    for kind in ("LogReg", "RandomForest"):
        m = model(kind).fit(X_all.iloc[tr], y_all[tr]); p = m.predict(X_all.iloc[test_idx]); yt = y_all[test_idx]
        rec = recall_score(yt, p, labels=CL, average=None, zero_division=0)
        res.append(dict(n=-1, model=kind, bal_acc=rec.mean(), **{f"rec_{c}": r for c, r in zip(CL, rec)}))

r = pd.DataFrame(res)
summ = r.groupby(["model", "n"]).agg(bal_acc=("bal_acc", "mean"), sd=("bal_acc", "std"),
                                     rec_Normal=("rec_Normal", "mean"), rec_Hep=("rec_Hepatitis", "mean"),
                                     rec_Cir=("rec_Cirrhosis", "mean")).round(3)
print(summ.to_string())
summ.to_csv(Path(__file__).with_name("blood_sample_size_results.csv"))
