"""Train the blood-test model (Normal / Hepatitis / Cirrhosis) from data/dataset/bloodwork.

- model selection by repeated stratified CV on the TRAIN split only
- the TEST split is touched once, at the end, for the reported numbers
- saves backend/models/blood_model.joblib (full pipeline: impute -> log1p -> scale -> classifier)
  and backend/models/blood_metrics.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import (balanced_accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data" / "dataset" / "bloodwork", ROOT / "backend" / "models"
OUT.mkdir(parents=True, exist_ok=True)
FEATS = ["alb", "alp", "alt", "ast", "bil"]           # albumin, ALP, ALT (SGPT), AST (SGOT), bilirubin
LOG_IDX = [FEATS.index(f) for f in ("alp", "alt", "ast", "bil")]
CLASSES = ["Normal", "Hepatitis", "Cirrhosis"]

df = pd.concat([pd.read_csv(p) for p in DATA.glob("*/*_raw_clean.csv")], ignore_index=True)
train, test = df[df.split == "train"], df[df.split == "test"]
Xtr, ytr, Xte, yte = train[FEATS], train.label, test[FEATS], test.label
print("train", ytr.value_counts().to_dict(), "| test", yte.value_counts().to_dict())

def pipe(clf):
    # log1p via numpy (not a function defined in this script), so the saved model can be loaded by any other program
    log = ColumnTransformer([("log1p", FunctionTransformer(np.log1p), LOG_IDX)], remainder="passthrough")
    return make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler(), clf)

candidates = {
    "LogisticRegression": pipe(LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
    "RandomForest": pipe(RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample",
                                                random_state=0, n_jobs=1)),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
cv_res = {}
for name, m in candidates.items():
    s = cross_validate(m, Xtr, ytr, cv=cv, scoring={"bal_acc": "balanced_accuracy", "macro_f1": "f1_macro"})
    cv_res[name] = {k: (float(s[f"test_{k}"].mean()), float(s[f"test_{k}"].std())) for k in ("bal_acc", "macro_f1")}
    print(f"CV {name:19s} balanced_acc {cv_res[name]['bal_acc'][0]:.3f} +/- {cv_res[name]['bal_acc'][1]:.3f}"
          f" | macro_f1 {cv_res[name]['macro_f1'][0]:.3f}")
best = max(cv_res, key=lambda k: cv_res[k]["bal_acc"][0])
print("selected:", best)

model = candidates[best].fit(Xtr, ytr)
pred = model.predict(Xte)
proba = model.predict_proba(Xte)
prec, rec, f1, sup = precision_recall_fscore_support(yte, pred, labels=CLASSES, zero_division=0)
cm = confusion_matrix(yte, pred, labels=CLASSES)

# bootstrap 95% CI for balanced accuracy (test set is tiny -> wide intervals are the honest result)
rng = np.random.default_rng(0)
bs = []
for _ in range(2000):
    i = rng.integers(0, len(yte), len(yte))
    if len(set(yte.values[i])) == 3:
        bs.append(balanced_accuracy_score(yte.values[i], pred[i]))
ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

metrics = dict(
    model=best, classes=CLASSES, features=FEATS,
    train_counts=ytr.value_counts().to_dict(), test_counts=yte.value_counts().to_dict(),
    cv_5x5_on_train=cv_res,
    test=dict(accuracy=float(accuracy_score(yte, pred)),
              balanced_accuracy=float(balanced_accuracy_score(yte, pred)),
              balanced_accuracy_95ci=ci, macro_f1=float(f1_score(yte, pred, average="macro")),
              per_class={c: dict(precision=float(p), recall=float(r), f1=float(f), support=int(s))
                         for c, p, r, f, s in zip(CLASSES, prec, rec, f1, sup)},
              confusion_matrix=dict(labels=CLASSES, matrix=cm.tolist())),
    notes="No Fatty Liver class: no blood data with that label exists. Test set is small; see CI.")
joblib.dump(dict(model=model, classes=list(model.classes_), features=FEATS), OUT / "blood_model.joblib")
json.dump(metrics, open(OUT / "blood_metrics.json", "w"), indent=2)

print("\nTEST (held-out, touched once)")
print(f"accuracy {metrics['test']['accuracy']:.3f} | balanced_acc {metrics['test']['balanced_accuracy']:.3f} "
      f"(95% CI {ci[0]:.2f}-{ci[1]:.2f}) | macro_f1 {metrics['test']['macro_f1']:.3f}")
for c in CLASSES:
    d = metrics["test"]["per_class"][c]
    print(f"  {c:10s} precision {d['precision']:.2f} recall {d['recall']:.2f} n={d['support']}")
print("confusion matrix (rows=true, cols=pred", CLASSES, ")\n", cm)
