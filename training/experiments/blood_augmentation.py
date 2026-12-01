"""Does augmenting Hepatitis / Cirrhosis help? Compared by repeated 5x10 CV on the TRAIN split only.

Synthetic rows are made inside each training fold (after impute/log/scale fitted on that fold);
validation folds contain real patients only. The test split is not used here.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
FEATS = ["alb", "alp", "alt", "ast", "bil"]
CL = ["Normal", "Hepatitis", "Cirrhosis"]
df = pd.concat([pd.read_csv(p) for p in (ROOT / "data" / "dataset" / "bloodwork").glob("*/*_raw_clean.csv")],
               ignore_index=True)
tr = df[df.split == "train"].reset_index(drop=True)
X, y = tr[FEATS].to_numpy(float), tr.label.to_numpy()

def prep():
    log = ColumnTransformer([("log1p", FunctionTransformer(np.log1p), [1, 2, 3, 4])], remainder="passthrough")
    return make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler())

def augment(Z, y, target, method, rng, k=5):
    Zs, ys = [Z], [y]
    for c in ("Hepatitis", "Cirrhosis"):
        M = Z[y == c]
        n = target - len(M)
        if n <= 0:
            continue
        i = rng.integers(0, len(M), n)
        if method == "smote":                     # interpolate between a patient and a same-class neighbour
            nb = NearestNeighbors(n_neighbors=k + 1).fit(M).kneighbors(M, return_distance=False)[:, 1:]
            j = nb[i, rng.integers(0, k, n)]
            new = M[i] + rng.random((n, 1)) * (M[j] - M[i])
        elif method == "jitter":                  # copy a patient + small noise (0.1 standard deviations)
            new = M[i] + rng.normal(0, 0.1, (n, M.shape[1]))
        else:                                     # plain duplication
            new = M[i]
        Zs.append(new); ys.append(np.full(n, c))
    return np.vstack(Zs), np.concatenate(ys)

variants = [("class weights (current)", None, None)] + [(f"{m} to {t}", m, t) for m in ("smote", "jitter", "duplicate")
                                                        for t in (60, 150, 420) if not (m == "duplicate" and t != 150)]
models = {"LogReg": lambda w: LogisticRegression(max_iter=5000, class_weight=w),
          "RandomForest": lambda w: RandomForestClassifier(150, min_samples_leaf=2, class_weight=w, random_state=0)}
rows = []
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
for fold, (a, b) in enumerate(cv.split(X, y)):
    p = prep().fit(X[a])
    Za, Zb = p.transform(X[a]), p.transform(X[b])
    for name, method, target in variants:
        Zt, yt = (Za, y[a]) if method is None else augment(Za, y[a], target, method, np.random.default_rng(fold))
        for mname, make in models.items():
            pred = make("balanced" if method is None else None).fit(Zt, yt).predict(Zb)
            pr, rc, f1, _ = precision_recall_fscore_support(y[b], pred, labels=CL, zero_division=0)
            rows.append(dict(model=mname, variant=name, bal_acc=rc.mean(), macro_f1=f1.mean(), rec_normal=rc[0],
                             rec_hep=rc[1], rec_cirr=rc[2], prec_hep=pr[1], prec_cirr=pr[2]))

out = pd.DataFrame(rows).groupby(["model", "variant"], sort=False).mean().round(3)
print(out.to_string())
out.to_csv(Path(__file__).with_name("blood_augmentation_results.csv"))
