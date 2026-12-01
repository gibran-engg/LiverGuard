"""Train the blood-test model (Normal / Fatty Liver / Hepatitis / Cirrhosis) from data/dataset/bloodwork.

- Fatty Liver rows are SYNTHETIC (Fatty_Liver_synthetic.csv, sampled from published NAFLD statistics by
  data/prep/04_synthesize_fatty_liver.py). Its train AND test rows are synthetic, so its test score says only
  how well the model separates that published distribution, not how it does on real fatty-liver patients.

- Hepatitis and Cirrhosis are augmented with SMOTE (synthetic rows interpolated between real same-class
  patients). Augmentation happens ONLY on training data, inside each CV fold; validation and test rows are
  always real patients. Run with --no-augment to use class weights instead.
- model selection by repeated stratified CV on TRAIN only (balanced accuracy; the simpler model is kept unless
  the other is clearly better)
- the TEST split is evaluated at the end, after selection
- saves models/blood/blood_model.joblib (full pipeline: impute -> log1p -> scale -> classifier),
  models/blood/blood_metrics.json and models/blood/model_card.json (provenance + limitations, read by inference)

    python training/train_blood.py [--no-augment] [--out-dir DIR] [--overwrite]
Existing artifacts are never replaced unless --overwrite is given.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (balanced_accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                 # so `liverguard` imports without `pip install -e .`
from liverguard.inference import artifacts           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-augment", action="store_true", help="class weights instead of SMOTE")
ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "blood")
ap.add_argument("--overwrite", action="store_true", help="replace an existing model in --out-dir")
ARGS = ap.parse_args()
DATA, OUT = ROOT / "data" / "dataset" / "bloodwork", ARGS.out_dir
if (OUT / "blood_model.joblib").exists() and not ARGS.overwrite:
    sys.exit(f"{OUT / 'blood_model.joblib'} already exists. Use --overwrite to replace it, or --out-dir.")
OUT.mkdir(parents=True, exist_ok=True)
FEATS = ["alb", "alp", "alt", "ast", "bil"]           # albumin, ALP, ALT (SGPT), AST (SGOT), bilirubin
LOG_IDX = [FEATS.index(f) for f in ("alp", "alt", "ast", "bil")]
CLASSES = ["Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"]
AUGMENT = not ARGS.no_augment
TARGET = 200                                          # training rows per minority class after augmentation

DATA_FILES = sorted(p for p in DATA.glob("*/*.csv") if not p.name.endswith("_normalised.csv"))
SYNTHETIC_ID_START = 100_000                          # SMOTE rows written by data/prep/05_augment_bloodwork.py
df = pd.concat([pd.read_csv(p) for p in DATA_FILES], ignore_index=True)
train, test = df[df.split == "train"], df[df.split == "test"]
# CV runs on rows that are not file-SMOTE rows: a SMOTE row blended from a validation patient would leak it into
# the training fold. Inside each fold, fit() re-applies the same SMOTE (to TARGET) on that fold's rows only.
cv_rows = train[train.record_id < SYNTHETIC_ID_START]
Xcv, ycv = cv_rows[FEATS], cv_rows.label
file_smote = {c: int(((train.label == c) & (train.record_id >= SYNTHETIC_ID_START)).sum()) for c in CLASSES}
if not AUGMENT:                                       # --no-augment: no SMOTE rows at all, class weights instead
    train = cv_rows
Xtr, ytr, Xte, yte = train[FEATS], train.label, test[FEATS], test.label
print("train", ytr.value_counts().to_dict(), "| test", yte.value_counts().to_dict())

def pipe(clf):
    # log1p via numpy (not a function defined in this script), so the saved model can be loaded by any other program
    log = ColumnTransformer([("log1p", FunctionTransformer(np.log1p), LOG_IDX)], remainder="passthrough")
    return make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler(), clf)

def smote(Z, y, rng, k=5):
    """Raise each minority class to TARGET rows by interpolating between a patient and a same-class neighbour."""
    Zs, ys = [Z], [y]
    for c in ("Hepatitis", "Cirrhosis"):
        M = Z[y == c]
        n = max(TARGET - len(M), 0)
        i = rng.integers(0, len(M), n)
        nb = NearestNeighbors(n_neighbors=k + 1).fit(M).kneighbors(M, return_distance=False)[:, 1:]
        j = nb[i, rng.integers(0, k, n)]
        Zs.append(M[i] + rng.random((n, 1)) * (M[j] - M[i]))
        ys.append(np.full(n, c))
    return np.vstack(Zs), np.concatenate(ys)


def fit(name, X, y, seed=0):
    """Fit preprocessing on real rows, augment, fit the classifier; return one plain sklearn pipeline."""
    weight = None if AUGMENT else "balanced"
    clf = (LogisticRegression(C=1.0, max_iter=5000, class_weight=weight) if name == "LogisticRegression"
           else RandomForestClassifier(300, min_samples_leaf=2, class_weight=weight, random_state=0, n_jobs=1))
    prep = pipe(clf)[:-1]
    Z, labels = prep.fit_transform(X), np.asarray(y)
    if AUGMENT:
        Z, labels = smote(Z, labels, np.random.default_rng(seed))
    clf.fit(Z, labels)
    return make_pipeline(*[step for _, step in prep.steps], clf)


print("augmentation:", f"SMOTE to {TARGET} per minority class (training rows only)" if AUGMENT else "off (class weights)")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
cv_res = {}
for name in ("LogisticRegression", "RandomForest"):
    scores = []
    for fold, (a, b) in enumerate(cv.split(Xcv, ycv)):
        p_val = fit(name, Xcv.iloc[a], ycv.iloc[a], fold).predict(Xcv.iloc[b])
        scores.append((balanced_accuracy_score(ycv.iloc[b], p_val), f1_score(ycv.iloc[b], p_val, average="macro")))
    scores = np.array(scores)
    cv_res[name] = dict(bal_acc=(float(scores[:, 0].mean()), float(scores[:, 0].std())),
                        macro_f1=(float(scores[:, 1].mean()), float(scores[:, 1].std())))
    print(f"CV {name:19s} balanced_acc {cv_res[name]['bal_acc'][0]:.3f} +/- {cv_res[name]['bal_acc'][1]:.3f}"
          f" | macro_f1 {cv_res[name]['macro_f1'][0]:.3f}")
# Keep the simpler model (logistic regression) unless the forest's balanced accuracy is better by more than one
# standard deviation across folds. With so few sick patients, smaller differences are noise.
lr, rf = cv_res["LogisticRegression"]["bal_acc"], cv_res["RandomForest"]["bal_acc"]
best = "RandomForest" if rf[0] - lr[0] > lr[1] else "LogisticRegression"
print("selected:", best)

model = fit(best, Xtr, ytr)
pred = model.predict(Xte)
proba = model.predict_proba(Xte)
prec, rec, f1, sup = precision_recall_fscore_support(yte, pred, labels=CLASSES, zero_division=0)
cm = confusion_matrix(yte, pred, labels=CLASSES)

# bootstrap 95% CI for balanced accuracy (test set is tiny -> wide intervals are the honest result)
rng = np.random.default_rng(0)
bs = []
for _ in range(2000):
    i = rng.integers(0, len(yte), len(yte))
    if len(set(yte.values[i])) == len(CLASSES):
        bs.append(balanced_accuracy_score(yte.values[i], pred[i]))
ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

metrics = dict(
    model=best, classes=CLASSES, features=FEATS,
    train_counts=ytr.value_counts().to_dict(), test_counts=yte.value_counts().to_dict(),
    cv_5x10_on_train=cv_res, selection_rule="logistic regression unless random forest balanced accuracy is higher by more than 1 SD",
    augmentation=(dict(method="SMOTE", rows_per_minority_class=TARGET,
                       synthetic_rows_in_dataset_files={c: n for c, n in file_smote.items() if n},
                       extra_rows_added_at_fit={c: int(max(TARGET - (ytr == c).sum(), 0))
                                                for c in ("Hepatitis", "Cirrhosis")},
                       cv="file SMOTE rows excluded; SMOTE re-applied inside each training fold",
                       applied_to="training rows only") if AUGMENT else "none (class weights)"),
    test=dict(accuracy=float(accuracy_score(yte, pred)),
              balanced_accuracy=float(balanced_accuracy_score(yte, pred)),
              balanced_accuracy_95ci=ci, macro_f1=float(f1_score(yte, pred, average="macro")),
              per_class={c: dict(precision=float(p), recall=float(r), f1=float(f), support=int(s))
                         for c, p, r, f, s in zip(CLASSES, prec, rec, f1, sup)},
              confusion_matrix=dict(labels=CLASSES, matrix=cm.tolist())),
    notes="Fatty Liver train and test rows are synthetic (published NAFLD statistics, Zhong et al. 2019); "
          "its test score is not a real-patient result. Test set is small; see CI.")
joblib.dump(dict(model=model, classes=list(model.classes_), features=FEATS), OUT / "blood_model.joblib")
json.dump(metrics, open(OUT / "blood_metrics.json", "w"), indent=2)

# ---- model card (read by src/liverguard/inference) ----
# Which of the 5 values were missing before imputation is only recorded in data/interim (03 imputes before saving).
interim = ROOT / "data" / "interim" / "blood_clean.csv"
missing_by_class = None
if interim.exists():
    pre = pd.read_csv(interim).set_index("record_id")
    real = train.record_id.isin(pre.index).values                    # synthetic Fatty Liver ids are not in interim
    miss = np.zeros(len(train), bool)
    miss[real] = pre.loc[train.record_id[real], FEATS].isna().any(axis=1).values
    missing_by_class = {c: int(((ytr.values == c) & miss).sum()) for c in CLASSES}
pc = metrics["test"]["per_class"]
name = f"blood-{'logreg' if best == 'LogisticRegression' else 'rf'}-{'smote' if AUGMENT else 'classweights'}"
artifacts.write_model_card(OUT / "blood_model.joblib", dict(
    model_id=name, modality="blood", classes=list(model.classes_), features=FEATS,
    units=dict(alb="g/L", alp="U/L", alt="U/L", ast="U/L", bil="umol/L"), units_note="inferred from value ranges; "
    "the UCI HCV page does not state units",
    description=f"{best} on 5 blood values (median imputation -> log1p -> standardise), "
                + (f"Hepatitis/Cirrhosis SMOTE-augmented to {TARGET} training rows each (rows stored in the "
                   "dataset files by data/prep/05_augment_bloodwork.py)." if AUGMENT else "class weights."),
    intended_use="Academic research prototype only. Not for diagnosis or any clinical decision.",
    training_data=dict(source="UCI HCV data (dataset 571), cleaned by data/sql/clean_blood.sql + data/prep/03; "
                              "Fatty Liver: synthetic rows from data/prep/04_synthesize_fatty_liver.py "
                              "(Zhong et al. 2019, PLoS ONE 14(12):e0225792)",
                       train_counts={k: int(v) for k, v in ytr.value_counts().items()},
                       fingerprint_sha256=artifacts.fingerprint_files(DATA_FILES)),
    training_ranges={f: [float(Xtr[f].min()), float(Xtr[f].max())] for f in FEATS},
    missing_in_training_by_class=missing_by_class,
    evaluation_summary=dict(
        test_set=f"held-out split, n={len(yte)} ({', '.join(f'{c} {int((yte == c).sum())}' for c in CLASSES)})",
        balanced_accuracy=round(metrics["test"]["balanced_accuracy"], 3),
        balanced_accuracy_95ci=[round(x, 2) for x in ci],
        recall={c: f"{round(pc[c]['recall'] * pc[c]['support'])}/{pc[c]['support']}" for c in CLASSES},
        precision={c: round(pc[c]["precision"], 2) for c in CLASSES},
        cv_balanced_accuracy_train=[round(x, 3) for x in cv_res[best]["bal_acc"]],
        caveat="The test set was seen before the final model-selection rule was fixed (docs/METHODOLOGY.md)."),
    score_note=("Classifier trained on SMOTE-oversampled data: scores over-represent Hepatitis/Cirrhosis relative to "
                "real frequencies and are not probabilities of disease." if AUGMENT else
                "Classifier trained with class weights: scores are not calibrated probabilities of disease."),
    limitations=[
        "Trained on 463 patients from one public cohort (UCI HCV); only 19 Hepatitis and 24 Cirrhosis training cases.",
        "Fatty Liver is learned from SYNTHETIC rows sampled from published NAFLD statistics (not real patients); "
        "its test rows are synthetic too, so its test score is not a real-patient result.",
        "Fatty liver bloodwork overlaps heavily with normal bloodwork in reality; expect Normal/Fatty Liver confusion.",
        "Hepatitis means Hepatitis C in this cohort; Normal means blood donors.",
        "Test set has 5 Hepatitis and 6 Cirrhosis patients: per-class performance is highly uncertain.",
        "In this cohort cirrhosis patients have unusually low ALT; the model may rely on a cohort-specific pattern.",
        "Units are inferred, not documented by the data provider.",
        "No external validation has been performed.",
    ],
    code=artifacts.git_info(ROOT), libraries=artifacts.library_versions("scikit-learn", "numpy", "pandas", "joblib"),
    metrics_file="blood_metrics.json"))

print("\nTEST (held out from training; Fatty Liver rows are synthetic, all others real patients)")
print(f"accuracy {metrics['test']['accuracy']:.3f} | balanced_acc {metrics['test']['balanced_accuracy']:.3f} "
      f"(95% CI {ci[0]:.2f}-{ci[1]:.2f}) | macro_f1 {metrics['test']['macro_f1']:.3f}")
for c in CLASSES:
    d = metrics["test"]["per_class"][c]
    print(f"  {c:10s} precision {d['precision']:.2f} recall {d['recall']:.2f} n={d['support']}")
print("confusion matrix (rows=true, cols=pred", CLASSES, ")\n", cm)
