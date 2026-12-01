# Methodology

## System
User supplies blood values and/or an ultrasound image -> two independent models, each returning raw class scores with
warnings and limitations -> a rule-based consistency report that compares only their top-ranked classes and never
produces a combined diagnosis -> shown in the UI with the saved evaluation results. Design details are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Model 1 - Ultrasound (`training/train_ultrasound.py`)
- ResNet18, ImageNet-initialised, fully fine-tuned; 3 classes (Normal, Fatty Liver, Cirrhosis).
  `--freeze-backbone` trains only the final layer (CPU fallback).
- Grayscale 224x224 input replicated to 3 channels; normalised with train-set pixel mean/std.
- Augmentation: small rotation/translation/scale, horizontal flip, brightness/contrast jitter. No vertical flip.
- Class-weighted cross-entropy; AdamW + cosine schedule; mixed precision on CUDA; early stopping on validation balanced accuracy.
- Temperature scaling on the validation split. That split shares sources and scanners with training, so the scaled
  scores are at best calibrated *for those sources*. With external accuracy near chance, they say nothing about other
  scanners and are presented as raw scores, not confidence.

### Reported results (GPU machine, 2026-11-29; artifact not in this repository; not reproduced here)
Early stop at epoch 13, temperature 1.41. Balanced accuracy: val 0.963, internal test 0.920, **external test (Byra)
0.522** (accuracy 0.698). The source of these figures is the console output logged in `progress.txt`.

### Why the internal score is not evidence of disease recognition
- Every internal Fatty Liver image is from BEHSOF; source B (134 images) is Cirrhosis only. Recognising the source is
  enough to score well internally.
- Overlay text remains after the central crop and correlates with class within BEHSOF (DATA.md).
- BEHSOF has ~113 patients for ~1,570 images and no IDs: frames of one patient are very likely split across
  train/test.
- `training/experiments/ultrasound_source_check.py` trains a classifier on 8 simple image statistics (no anatomy)
  to measure how far class can be guessed from source appearance alone. Its outputs are printed, not saved;
  re-run it to obtain the numbers before citing them.

### Ultrasound experiments (`training/experiments/ultrasound_fixes.py`, results in `ultrasound_fixes_dev.csv`)
A quick CPU screen: frozen ImageNet ResNet18 features + logistic regression (not the fine-tuned model). Byra patients
are split once into a *dev* half (used to compare variants, about 27 patients) and a *hold* half (to be looked at only
after a variant is chosen; **not yet evaluated**).

| Preprocessing | Training data | Internal test bal. acc. | Byra dev bal. acc. | Byra dev patient AUC |
|---|---|---|---|---|
| baseline | original | 0.769 | 0.766 | 0.836 |
| baseline | without source B | 0.658 | 0.713 | 0.849 |
| window crop | original | 0.735 | 0.687 | 0.757 |
| window crop | without source B | 0.627 | 0.719 | 0.770 |
| window + smooth | original | 0.699 | 0.547 | 0.855 |
| window + smooth + equalise | original | 0.750 | 0.559 | 0.776 |

Reading: the frozen-feature baseline reached 0.766 on the dev half. That figure is preliminary: it rests on about 27
patients and a different model and protocol, so it **cannot be compared with the 0.52 external result** of the
fine-tuned network. The crop variants did not help. A text-erasure experiment was started and not finished. None of
this shows the model to be reliable, and `train_ultrasound.py` has not been changed to adopt any variant.

### CPU demo artifact
To give the local demo a working model, a frozen-backbone model (`us-resnet18-frozen`) was trained on CPU on
2026-12-01. Its metrics are in `models/ultrasound/ultrasound_metrics.json` and its model card. It is not the
reported GPU model.

## Model 2 - Blood (`training/train_blood.py`)
- Inputs: ALB, ALP, ALT (SGPT), AST (SGOT), BIL. Pipeline: median imputation -> log1p -> standardise -> classifier.
- 3 classes (Normal, Hepatitis, Cirrhosis). Training rows: Normal 420, Hepatitis 19, Cirrhosis 24.
- **Augmentation (SMOTE):** Hepatitis and Cirrhosis are each raised to 150 rows by interpolating between a real patient
  and one of its 5 nearest same-class neighbours. Preprocessing is fitted on the real rows first. Synthetic rows exist
  only in training data: validation folds and the test set contain real patients only. They are not new patients.
  `--no-augment` uses class weights instead.
- Logistic regression vs random forest, compared by repeated stratified 5x10 CV on train only. Logistic regression is
  kept unless the forest's balanced accuracy is higher by more than one standard deviation across folds.
  CV balanced accuracy: logistic regression 0.819 +/- 0.084, random forest 0.844 +/- 0.086.
- **Disclosure:** this selection rule was set after an earlier macro-F1 rule had picked the random forest and its test
  result (1 of 5 Hepatitis cases detected) had been seen. The blood test set was therefore not fully untouched.

### Does augmentation help? (`training/experiments/blood_augmentation.py`, CV on train only)
| Logistic regression | Balanced accuracy | Macro F1 | Hepatitis recall | Hepatitis precision |
|---|---|---|---|---|
| Class weights, no augmentation | 0.821 | 0.724 | 0.68 | 0.31 |
| SMOTE to 150 | 0.819 | 0.777 | 0.65 | 0.48 |

Augmentation did **not** improve balanced accuracy. It traded a little recall for fewer false Hepatitis alarms. The
limit is the number of real sick patients.

| Test set | Accuracy | Balanced accuracy | Macro F1 | Hepatitis precision / recall |
|---|---|---|---|---|
| Class weights | 0.931 | 0.806 | 0.744 | 0.40 / 0.80 |
| SMOTE (current) | 0.948 | 0.813 | 0.774 | 0.50 / 0.80 |

The test set has only 5 Hepatitis and 6 Cirrhosis patients, so these differences amount to a couple of cases.

**Reproduced on 2026-12-01** (fresh Python 3.11 environment, scikit-learn 1.9.1): CV 0.819 +/- 0.084, test balanced
accuracy 0.813 (95% CI 0.59-0.99), Hepatitis 4/5 (precision 0.50), Cirrhosis 4/6 (precision 0.80), Normal 102/105.
Re-scoring the saved artifact through the inference service gives the same test result
(`research/evaluation/evaluate_artifacts.py`).

Score caveat: because training rows are SMOTE-oversampled, the classifier's scores over-represent Hepatitis and
Cirrhosis relative to real frequencies. They are shown as uncalibrated scores, never as probabilities of disease.
Inputs with a missing value are imputed with the (Normal-dominated) training median. In training, only sick patients
had missing values, so imputation can pull a sick patient's scores towards Normal. The API warns about this.

## Inference
- `src/liverguard/inference/{blood,ultrasound}.py` load the saved artifacts and their `model_card.json`. They never
  run training code.
- Blood: unit conversion and technical validation (`preprocessing/blood.py`), then the saved sklearn pipeline
  (imputation, log1p and scaling as fitted in training).
- Ultrasound: the exact dataset formatting from `data/prep/04` (byte-for-byte tested), the training normalisation,
  no augmentation, and the temperature stored in the checkpoint.

## Fusion: deliberately not trained
The earlier plan (a weighted log-linear rule and a stacked logistic regression, fitted and evaluated on *simulated
pairs*) was dropped. Randomly pairing a blood record and an image with the same label builds in conditional
independence, so any "fusion gain" is guaranteed by construction and carries no information about real patients.
Without paired data there is also nothing to fit fusion weights on. Synthetic pairs were therefore not used for
training or for reporting any performance.

## Consistency check (implemented: `src/liverguard/fusion/consistency.py`)
A transparent rule-based report. It compares only the two top-ranked classes. Both in {Normal, Cirrhosis} and equal
gives *consistent*; both in that set and different gives *disagreement*; anything involving Fatty Liver (no blood
class) or Hepatitis (no ultrasound class) gives *not directly comparable*. A failed or missing modality gives
*single modality* or *no valid prediction*. It flags a small top-score gap (hand-picked display threshold 0.2,
not validated), any warnings, and failed modalities. It never outputs a combined class and never combines scores.
What it cannot do: confirm a condition, detect a mismatched patient, or have a measured accuracy. All of these need
paired data. Its behaviour is covered by unit tests on hand-written model outputs (`tests/test_fusion.py`); those
tests check the logic and are not evidence of performance.

## Evaluation protocol
- Splits made before any statistics are computed; group-aware for images; test sets used for reporting only
  (one exception, the blood model's selection rule: see the disclosure under Model 2).
- Metrics: balanced accuracy, per-class precision/recall, confusion matrix; bootstrap 95% CI for the small blood test set.
- Ultrasound reported per scanner source, plus the patient-level external test (Byra) for Normal vs Fatty.
- Plain accuracy alone is never reported (classes are heavily imbalanced).
- Every artifact has a model card (artifact sha256, git commit, data fingerprint, library versions, evaluation
  summary, limitations). `research/evaluation/evaluate_artifacts.py` re-scores the artifacts through the inference
  path and checks the result against the saved metrics.
- The Byra *hold* half stays reserved for the single final check of a chosen ultrasound preprocessing variant. The
  standard training script reports the full Byra external test, which includes the hold half. This was already the
  case for the reported 0.52 run, so that run's result on the hold half has been seen.

## Limitations (to state in the report)
- Research prototype, not a medical device. Outputs are model scores, not diagnoses.
- No paired data: the two models were trained on different patients, and their combination cannot be validated.
- Class definitions differ across sources (DATA.md). Hepatitis means Hepatitis C only. The ultrasound model has no
  Hepatitis class and the blood model has no Fatty Liver class.
- Very small minority classes (54 sick blood patients; test 5 + 6), and a blood test set that was seen before the
  final selection rule was fixed.
- Ultrasound: source/class confounding, residual overlay text, likely BEHSOF patient leakage, near-chance external
  result, and unconfirmed provenance of the fibrosis set.
- Blood units are inferred. Cirrhosis has a cohort-specific low-ALT pattern. Missingness is informative, and
  imputation masks it.
- Labels were not clinically re-verified, and no external validation of the blood model has been performed.
