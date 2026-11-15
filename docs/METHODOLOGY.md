# Methodology

## System
User supplies blood values and an ultrasound image -> two independent models -> late fusion -> verdict with
confidence + consistency check -> shown in the UI together with the saved evaluation metrics.

## Model 1 - Ultrasound (`training/train_ultrasound.py`)
- ResNet18, ImageNet-initialised, fully fine-tuned; 3 classes (Normal, Fatty Liver, Cirrhosis).
- Grayscale 224x224 input replicated to 3 channels; normalised with train-set pixel mean/std.
- Augmentation: small rotation/translation/scale, horizontal flip, brightness/contrast jitter. No vertical flip.
- Class-weighted cross-entropy; AdamW + cosine schedule; mixed precision on CUDA; early stopping on validation balanced accuracy.
- Temperature scaling on the validation set so confidence values are better calibrated.

## Model 2 - Blood (`training/train_blood.py`)
- Inputs: ALB, ALP, ALT (SGPT), AST (SGOT), BIL. Pipeline: median imputation -> log1p -> standardise -> classifier.
- Logistic regression vs random forest (both class-balanced), selected by repeated stratified 5x5 CV on train only.
- 3 classes (Normal, Hepatitis, Cirrhosis).

## Fusion (planned)
- Each model outputs probabilities over its own classes. The union is {Normal, Fatty Liver, Hepatitis, Cirrhosis}.
- A model never votes on a class it has no data for (ultrasound: Hepatitis; blood: Fatty Liver).
- Late fusion: weighted log-linear (product-of-experts) rule over calibrated probabilities, compared with a stacked
  logistic regression. Weights are chosen on validation data.
- **Evaluation uses simulated pairs**: an ultrasound image and a blood record with the same class label are randomly matched
  (no public paired dataset exists). This assumes the two modalities are independent given the class, so a fusion
  gain on simulated pairs is expected by construction and is NOT clinical evidence. It is reported as a methodology demonstration.

## Consistency checker (planned)
Compare the two models' distributions and top classes; flag disagreement and advise further evaluation.
Because the modalities cover different classes, "ultrasound = Fatty Liver, blood = Hepatitis" is reported as
"evidence from different modalities points to different conditions" rather than a hard contradiction.
Genuine mismatched-patient detection cannot be validated without real paired data.

## Evaluation protocol
- Splits made before any statistics are computed; group-aware for images; held-out test touched once.
- Metrics: balanced accuracy, per-class precision/recall, confusion matrix; bootstrap 95% CI for the small blood test set.
- Ultrasound reported per scanner source, plus the patient-level external test (Byra) for Normal vs Fatty.
- Plain accuracy alone is never reported (classes are heavily imbalanced).

## Limitations (to state in the report)
Research prototype, not a medical device; no real paired data; Hepatitis C only; ultrasound has no Hepatitis class;
blood has no Fatty Liver class; very small minority classes; scanner-source shortcut risk; labels not clinically re-verified.
