# Data documentation

All data are public datasets downloaded by the team. Nothing was synthesised or invented.
Source details marked **[confirm]** must be checked against each dataset's download page and cited in the final report.

## Sources

| Folder in `data/raw` | Dataset | Modality | Used for |
|---|---|---|---|
| `hcv_a` | UCI Hepatitis C Virus (HCV) data (`hcvdat0.csv`), 615 rows | blood | Normal / Hepatitis / Cirrhosis |
| `ilpd` | Indian Liver Patient Dataset (UCI), 583 rows | blood | optional binary set, not used in the final dataset |
| `fibrosis_us` | Liver ultrasound, METAVIR stages F0-F4 **[confirm source/licence]** | ultrasound | F0 -> Normal, F4 -> Cirrhosis |
| `fatty_us` | BEHSOF NAFLD / Non-NAFLD ultrasound **[confirm source/licence]** | ultrasound | Fatty Liver, Normal |
| `byra_mat` | Byra et al., B-mode steatosis dataset (`..._IJCARS.mat`): 55 patients x 10 frames, fat fraction labels | ultrasound | Fatty Liver / Normal, patient-level external test |

Not used: SMC-LUD (HCC vs Hemangioma, liver tumours, no relevant labels) and UCI "hepatitis" (records survival outcome, not diagnosis).

## Class coverage (the key limitation)

| Class | Ultrasound | Blood |
|---|---|---|
| Normal | yes | yes |
| Fatty Liver | yes | **none** |
| Hepatitis | **none** | yes (Hepatitis C only) |
| Cirrhosis | yes | yes |

Classes with no data have an empty folder with a `README.txt`. No public dataset links an ultrasound to a blood test
of the same patient, so multimodal fusion can only be evaluated on **simulated pairs** (see METHODOLOGY.md).

## Blood cleaning (`data/sql/clean_blood.sql`, run by `data/prep/01_clean_blood.py`)
1. Keep classes Blood Donor (Normal), Hepatitis, Cirrhosis. Dropped: 7 "suspect donor", 21 Fibrosis (out of scope).
2. 'NA' -> NULL; physiologically impossible values removed (1 record). Clinical extremes are KEPT: sick patients
   genuinely have very high enzymes.
3. Features reduced to 5: albumin (ALB), ALP, ALT (= SGPT), AST (= SGOT), bilirubin (BIL).
4. Exact duplicates on these features removed (7).
5. `03_build_bloodwork.py`: stratified 80/20 split FIRST; missing values imputed with train medians;
   log1p on ALP/ALT/AST/BIL; z-score fitted on train only (`preprocessing.json`).

Final: Normal 525, Hepatitis 24, Cirrhosis 30.

## Ultrasound cleaning (`02_build_ultrasound_interim.py`, `04_build_ultrasound_final.py`)
| Step | Removed |
|---|---|
| Out-of-scope fibrosis stages F1-F3 | 2,511 |
| Exact duplicate files (md5): the fibrosis set had 6,323 files but only 1,536 unique images | 3,197 |
| Identical image present in two classes (label conflict) | 28 |
| Odd-resolution images present in one class only (source shortcut) | 52 |
| Near-duplicate groups spanning two classes (dHash) | 61 |
| Low-contrast / dark images | 10 |

Formatting: grayscale -> crop black border -> pad square -> central tissue window (removes burned-in text,
scanner UI and patient names, which otherwise leak the source) -> 224x224 PNG.

Splits (`manifest.csv`): group-aware StratifiedGroupKFold on near-duplicate groups so no group crosses splits;
Byra patients form `external_test` (patient-level, no Cirrhosis).

Final: Normal 579, Fatty Liver 1,817, Cirrhosis 287.

## Known data risks
- **Scanner/source shortcut**: 134 of 287 Cirrhosis images come from a scanner with no Normal images. Evaluate per source.
- **Effective sample size** is smaller than image counts (near-duplicate groups: Normal ~199, Cirrhosis ~235).
- **Tiny blood minority classes** (24 Hepatitis, 30 Cirrhosis): test sets have 5-6 cases; use cross-validation and report confidence intervals.
- Labels are taken from the dataset authors and were not clinically re-verified.
