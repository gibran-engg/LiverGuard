# Data documentation

All data are public datasets downloaded by the team. Nothing was synthesised for the datasets themselves (SMOTE rows
exist only inside blood-model training; see METHODOLOGY.md). Source details were checked online on 2026-12-01; the
findings are in [AUDIT.md](AUDIT.md#2-verified-facts) and summarised here.

## Sources

| Folder in `data/raw` | Dataset | Modality | Used for | Provenance status |
|---|---|---|---|---|
| `hcv_a` | UCI HCV data (dataset 571), `hcvdat0.csv`, 615 rows. Lichtinghagen, Klawonn, Hoffmann; CC BY 4.0 | blood | Normal / Hepatitis / Cirrhosis | Confirmed. **Units are not stated by UCI**; see Units |
| `fibrosis_us` | Kaggle *Liver Histopathology (Fibrosis) Ultrasound Images* (uploader `vibhingupta028`, declared CC BY-SA 4.0), 6,323 files F0-F4 | ultrasound | F0 -> Normal, F4 -> Cirrhosis | Per-stage counts match that upload exactly. The uploader attributes it to Joo et al., *IEEE Access* 11:9920-9930 (2023), doi:10.1109/ACCESS.2023.3240216. **Unconfirmed:** the paper reports 800x600 images from 8 scanners, our files are 640x480 and 449x464, and the upload contains only ~1,536 unique images |
| `fatty_us` | BEHSOF NAFLD / Non-NAFLD, via the Kaggle re-upload by `mahendarbyra` (1,517 + 152 .jpg) | ultrasound | Fatty Liver, Normal | Original: Zamanian et al., figshare doi:10.6084/m9.figshare.26389069 (2024). The Kaggle page states 113 individuals, middle frame of each video, and an original release *with clinical metadata*. The figshare page could not be opened (HTTP 403), so the metadata fields (and whether blood values are included) and the licence are **unverified**. Our copy has no metadata or patient IDs |
| `byra_mat` | Byra et al., Zenodo record 1009146, `dataset_liver_bmodes_steatosis_assessment_IJCARS.mat` | ultrasound | Normal / Fatty Liver, patient-level external test | **Confirmed**: md5 `c87da28a498eae0f0874408c7ac92524` matches Zenodo. 55 patients x 10 frames. Cite Byra et al., IJCARS 2018, doi:10.1007/s11548-018-1843-2 |
| `ilpd` | UCI ILPD (dataset 225), 583 rows, NE Andhra Pradesh; CC BY 4.0 | blood | Not used (see below) | Confirmed |

Not used: SMC-LUD (HCC vs haemangioma tumours, no relevant labels) and UCI "hepatitis" (survival outcome, not diagnosis).

## Class definitions (they differ by source)

| Class | Blood (UCI HCV) | Ultrasound |
|---|---|---|
| Normal | "0=Blood Donor" | fibrosis set: F0 (no fibrosis; fat status unknown) · BEHSOF: Non-NAFLD · Byra: liver fat 0-4% |
| Fatty Liver | **no data** | BEHSOF: NAFLD · Byra: liver fat 5-85% (`class` field of the .mat; fat % checked) |
| Hepatitis | "1=Hepatitis" (Hepatitis C cohort) | **no data** |
| Cirrhosis | "3=Cirrhosis" (HCV cohort) | fibrosis set: F4 |

The same word means different things across sources. "Normal" in blood means healthy donors, but in the fibrosis
images it only means "no fibrosis". This is one reason the two models' outputs cannot be fused or cross-validated.
Folders for classes without data contain a `README.txt`.

## Units (blood)

| Feature | Unit used | Basis |
|---|---|---|
| Albumin | g/L | inferred from values (median ~42) |
| ALP, ALT (SGPT), AST (SGOT) | U/L | inferred |
| Bilirubin | umol/L | inferred from values (median ~7) |

The data provider does not state units; these are inferences. The API converts g/dL (x10), mg/dL bilirubin (x17.1) and
ukat/L (x60). Enzyme activities also depend on the assay method, so values from other laboratories may not be
comparable even in U/L.

## Blood cleaning (`data/sql/clean_blood.sql`, run by `data/prep/01_clean_blood.py`)
1. Keep Blood Donor (Normal), Hepatitis and Cirrhosis. Dropped: 7 "suspect donor", 21 Fibrosis (out of scope).
2. 'NA' -> NULL. Implausible values removed (1 record) using the ranges in the SQL file. These same ranges are now
   the API's technical input limits. Clinical extremes are kept.
3. Features reduced to 5: ALB, ALP, ALT, AST, BIL.
4. Exact duplicates on these features removed (7).
5. `03_build_bloodwork.py`: stratified 80/20 split first, then median imputation using train medians, log1p, and a
   z-score fitted on train only (`preprocessing.json`).

Final: Normal 525, Hepatitis 24, Cirrhosis 30 (train 420/19/24, test 105/5/6).

**Missing values:** only in sick patients (Cirrhosis 6 rows, mostly ALP; Hepatitis 4 rows). Note that the
`*_raw_clean.csv` files are written **after** imputation, so they contain the imputed medians. Which values were
missing can be recovered only from `data/interim/blood_clean.csv` (the `n_missing` column counts all 10 HCV
features, not just the 5 used).

**Cohort-specific pattern:** cirrhosis patients here have a median ALT of 5.6 U/L, lower than the donors' 23. This is
a property of this dataset, not established clinical behaviour, and the model may rely on it.

## Ultrasound cleaning (`02_build_ultrasound_interim.py`, `04_build_ultrasound_final.py`)

| Step | Removed |
|---|---|
| Out-of-scope fibrosis stages F1-F3 | 2,511 |
| Exact duplicate files (md5): 6,323 fibrosis files contain only ~1,536 unique images | 3,197 |
| Identical image present in two classes (label conflict) | 28 |
| BEHSOF images not 1024x768 (odd size in one class only: a source shortcut) | 52 |
| Near-duplicate groups spanning two classes (dHash, Hamming <= 12) | 61 |
| Too dark / low contrast after cropping (04) | 10 |

Formatting (04): grayscale -> crop black border -> pad square -> central window (x 22-78%, y 22-90%) -> pad ->
224x224 LANCZOS PNG. The central window was meant to remove burned-in text. **It does not remove all of it**: text such
as "TIS/TIB" stays visible on many BEHSOF images (`training/experiments/ultrasound_sources.png`). Inference applies
the identical formatting (`src/liverguard/preprocessing/ultrasound.py`, tested byte for byte).

Splits (`manifest.csv`): StratifiedGroupKFold(7) on near-duplicate groups (5 folds train, 1 val, 1 test), so no
group crosses splits. Byra patients form `external_test` (patient-level, no Cirrhosis).

| Source | Normal | Fatty Liver | Cirrhosis | Total |
|---|---:|---:|---:|---:|
| A: fibrosis set 640x480 | 276 | 0 | 153 | 429 |
| B: fibrosis set 449x464 | 0 | 0 | 134 | 134 |
| C: BEHSOF 1024x768 | 133 | 1,437 | 0 | 1,570 |
| D: Byra (external test) | 170 | 380 | 0 | 550 |

## Known data risks

- **Source = class shortcut.** All internal Fatty Liver images are BEHSOF. Source B is Cirrhosis only (134 of 287).
  Residual overlay text correlates with class within BEHSOF: by a crude audit heuristic, BEHSOF Normal 92% vs Fatty
  37%. The figure of "63% vs 7%" quoted earlier is not produced by any script in the repository and is unverified.
- **BEHSOF patient leakage (likely).** About 113 people contributed ~1,570 kept images, and there are no patient IDs.
  Near-duplicate grouping does not group different frames of the same person, so internal Fatty-vs-Normal scores are
  optimistic.
- **Fibrosis set:** no patient IDs; heavy duplication; provenance unconfirmed.
- **Effective sample size** is below the image counts (near-duplicate groups: Normal 196, Fatty 1,358, Cirrhosis 235).
- **Tiny blood minority classes** (54 sick patients in total; test 5 + 6).
- No dataset pairs a blood test with an ultrasound of the same patient.
- Labels come from the dataset providers and were not clinically re-verified.

## ILPD: audited, not used

ILPD has a binary label (416 "liver patient" / 167 not) that does not map onto Normal/Hepatitis/Cirrhosis. Its units
are unstated and differ from HCV: bilirubin and albumin look like mg/dL and g/dL, and the ALP median (~200) is about
3x the HCV median, which suggests a different assay. Our cleaned copy (`data/interim/ilpd_clean.csv`) has 566 rows
after removing 4 rows with an empty A/G ratio and exact duplicates. **At most**, ILPD could serve as a separately
reported binary sanity probe after an explicit, documented unit decision. It must never be used for training or for
3-class claims. No such probe has been run.
