# LiverGuard: Repository audit (Phase 1)

Audit date: 2026-12-01. Audited state: commit `f301507` plus the uncommitted work in the tree on that date
(6 modified files and 6 untracked experiment files; a patch backup was taken before any change).

Every number below was recomputed from files in the repository, or comes from an external page that was checked on
the audit date. Where a claim could not be reproduced, it says so.

---

## 1. What exists

| Area | State on audit date |
|---|---|
| `data/zips`, `data/raw`, `data/interim` | Present on this machine (4.5 GB). Git-ignored. |
| `data/prep/00..04`, `data/sql/clean_blood.sql` | Complete, readable pipeline. Counts match the documentation exactly. |
| `data/dataset/` (tracked, 61 MB) | 2,683 ultrasound PNGs + `manifest.csv`; blood CSVs + `preprocessing.json`. |
| `training/train_blood.py`, `train_ultrasound.py` | Work. Both write into `backend/models/`. |
| `training/experiments/` | Three studies; two of them (`ultrasound_*`) plus results are **uncommitted**. |
| Model artifacts | **None on this machine.** `backend/models/` is empty. The reported runs were made on another (GPU) machine; their `.pt`/`.joblib`/metrics files are not in the repository. |
| Inference, fusion, backend, frontend | Not started: `backend/` and `frontend/` contain only a README. |
| Tests | None. |
| Environment | No `.venv`. This machine has no NVIDIA GPU and no PyTorch; the global Python is 3.14 (docs require 3.11/3.12). |

## 2. Verified facts

### Data counts (all reproduced from `manifest.csv` and the blood CSVs)

| Source | Normal | Fatty Liver | Cirrhosis | Total |
|---|---:|---:|---:|---:|
| A_fib_640x480 | 276 | 0 | 153 | 429 |
| B_fib_449x464 | 0 | 0 | 134 | 134 |
| C_behsof_1024x768 | 133 | 1,437 | 0 | 1,570 |
| D_byra_patientlevel | 170 | 380 | 0 | 550 |

| Split | Normal | Fatty | Cirrhosis | Of which source B (Cirrhosis) | Of which BEHSOF Normal |
|---|---:|---:|---:|---:|---:|
| train | 292 | 1,026 | 205 | 97 | 106 |
| val | 59 | 205 | 41 | 21 | 11 |
| test | 58 | 206 | 41 | 16 | 16 |
| external_test (Byra) | 170 | 380 | 0 | - | - |

* No near-duplicate group crosses a split (checked: 0).
* Distinct near-duplicate groups: Normal 196, Fatty 1,358, Cirrhosis 235.
* Exclusion counts match the documentation exactly (3,197 / 2,511 / 61 / 52 / 28 / 10).
* Blood: Normal 420/105, Hepatitis 19/5, Cirrhosis 24/6 (train/test). Medians match the brief.
* Missing values in the 5 features occur only in sick patients: Cirrhosis 6 rows (ALP 6, ALB 1), Hepatitis 4 rows
  (ALP 3, ALT 1). 9 rows miss one value and 1 row misses two.
* **The `*_raw_clean.csv` files are not raw:** `03_build_bloodwork.py` writes them *after* median imputation. The
  information about which values were missing survives only in the `n_missing` column.

### External sources (checked online on 2026-12-01)

| Dataset | Finding | Status |
|---|---|---|
| Byra et al. (Zenodo 1009146) | The `.mat` md5 `c87da28a498eae0f0874408c7ac92524` matches the Zenodo record exactly. 55 patients; `fat` 0-4% is class 0 (17 patients) and 5-85% is class 1 (38). Citation: Byra et al., IJCARS 2018, doi:10.1007/s11548-018-1843-2. | **Confirmed** |
| Fibrosis set ("Joo et al., IEEE Access 2023") | Our per-stage file counts (2114/861/793/857/1698 = 6,323) match the Kaggle upload *Liver Histopathology (Fibrosis) Ultrasound Images* (user `vibhingupta028`, declared CC BY-SA 4.0), which **attributes** the images to Joo et al., IEEE Access 11:9920-9930, 2023 (doi:10.1109/ACCESS.2023.3240216). However, the paper describes 800x600 images from 8 scanners, whereas our files are 640x480 or 449x464, and the 6,323 files contain only ~1,536 unique images. | **Attribution unconfirmed** (third-party upload; size discrepancy) |
| BEHSOF | Our copy (1,517 NAFLD + 152 Non-NAFLD = 1,669 .jpg) matches the Kaggle re-upload by `mahendarbyra`. That page states 113 individuals; images are the middle frame of each `.avi`; the original release (Zamanian et al., figshare doi:10.6084/m9.figshare.26389069.v4) includes clinical metadata (age, gender, BMI, steatosis stage, "biochemical features"). The figshare page returned HTTP 403 to the audit tool, so the list of metadata fields, whether blood values are included, and the licence **could not be verified**. Our copy has no metadata and no patient IDs. | **Partially verified** |
| UCI HCV (dataset 571) | 615 rows; CC BY 4.0; Lichtinghagen, Klawonn, Hoffmann. **The UCI page does not state units**: g/L for albumin and umol/L for bilirubin remain *inferred* from value ranges. | Units **inferred** |
| UCI ILPD (dataset 225) | 583 rows; 416 "liver patient" / 167 "non-liver patient"; NE Andhra Pradesh, India; CC BY 4.0; units not stated. | See section 5 |

## 3. Claims that are not supported, or need qualifying

| Claim (brief, docs or log) | Finding |
|---|---|
| Blood model: balanced accuracy ~0.81; 4/5 Hepatitis and 4/6 Cirrhosis detected | Not verifiable from artifacts (none are present). **Re-run in Phase 4**; see `progress.txt` for the result. |
| Ultrasound 0.92 internal / 0.52 external | Only in `progress.txt` (console output from the GPU machine). The metrics JSON is not in the repository. Cannot be reproduced here (no GPU, no artifact). Treat as **reported, unverified**. |
| "Simplified model ... ~0.77 on half of the new-scanner patients" | Reproduced from `ultrasound_fixes_dev.csv`: `baseline/original` reaches byra_dev balanced accuracy **0.766** (patient AUC 0.836). It is a frozen-feature logistic regression on the *dev* half (~27 patients), not a fine-tuned CNN. It is not comparable with the 0.52 result. |
| "Cropping experiments 0.55-0.69" | The CSV shows 0.547-0.719 across the crop variants (0.719 = `window`, without source B). |
| Scanner text on ~63% of healthy BEHSOF images vs ~7% of Fatty Liver | **No script or output in the repository produces these numbers.** A crude audit heuristic (bright marks on a dark bottom strip of the processed 224px images; not a text detector) gives BEHSOF Normal 92% vs BEHSOF Fatty 37%, Byra 12-21%, source B 47%. The **direction** of the confound is supported, and the sample sheet `ultrasound_sources.png` visibly shows "TIS/TIB" text after the central crop. The exact figures are **unverified**. |
| DATA.md: "central tissue window ... removes burned-in text" | **False as stated.** Text remains on many processed BEHSOF images (see the previous row). |
| README: "a late-fusion step combines them, and the UI shows the verdict with confidence" | Not built. There is no paired data, so a fused "verdict" with "confidence" cannot be validated. To be removed. |
| METHODOLOGY: "Temperature scaling ... so confidence values are better calibrated" | Calibrated on the *internal* validation set only. External accuracy is near chance, so external calibration is unknown. |
| Blood class scores | The logistic regression is trained on SMOTE-augmented data (minority classes inflated to 150 rows each), so its probabilities do **not** reflect real class frequencies. They must not be shown as probabilities of disease. |
| METHODOLOGY "Fusion (planned): weighted log-linear + stacking, weights chosen on validation data" | There are no paired validation data. Weights fitted on simulated pairs would be fitted to an assumption (conditional independence) that guarantees a gain by construction. **Dropped** in favour of a non-trained consistency check (section 7). |
| "Normal" as one clinical concept | The sources define it differently: fibrosis F0 (no fibrosis, steatosis unknown), BEHSOF Non-NAFLD, Byra <5% fat, HCV *blood donors*. "Cirrhosis" is F4 on images, and HCV-cohort cirrhosis in blood. |

## 4. Research-validity assessment

1. **Ultrasound internal metrics are not evidence of disease recognition.** Fatty Liver in train/val/test comes from
   one source (BEHSOF). 134 of 287 Cirrhosis images come from a scanner (source B) with no other class. Residual
   overlay text correlates with class inside BEHSOF. The single external check (Byra) is near chance (reported).
2. **BEHSOF patient leakage is near-certain.** 113 people contributed about 1,570 kept images (~14 per person). The
   dHash grouping only catches near-identical frames, and there are 1,358 Fatty groups, so frames from one patient
   almost certainly sit in different splits. Fatty-vs-Normal internal scores are optimistic by an unknown amount.
3. **Fibrosis set:** no patient IDs; heavy duplication (6,323 files, ~1,536 unique). Grouping mitigates exact and
   near-exact duplicates only.
4. **Blood:** 54 sick patients in total; test set 5 + 6. Any per-class number has very wide uncertainty. The test set
   was looked at before the final model-selection rule was set (already disclosed). Missingness is perfectly
   informative (sick only), and median imputation fills it with Normal-like values.
5. **The low ALT in cirrhosis** (median 5.6 U/L, below the donors' 23) is a property of this cohort. It may reflect
   the cohort, the assay or the data. It must not be presented as general clinical behaviour, and the model
   leans on it.
6. **Fusion cannot be validated.** There is no shared patient, the class spaces overlap only on {Normal, Cirrhosis},
   and even those labels are defined differently across sources.

## 5. ILPD as an external lead (not incorporated)

* Binary label ("liver patient" / not). It does not map to Normal/Hepatitis/Cirrhosis.
* Units differ from the HCV set. TB is likely mg/dL and ALB g/dL (values ~0.7 and ~3.3), and Alkphos has a median of
  roughly 200 against 66 in HCV, which suggests a different ALP method or reference. Every unit is unstated, so a
  conversion would itself be an assumption.
* Our cleaned copy has 566 rows: 4 rows with an empty A/G ratio and exact duplicates were removed.
* No overlap is possible with the HCV cohort (different country and institutions), but that cannot be proven.
* **Possible use:** at most a binary sanity probe ("does the blood model put liver patients away from Normal?"),
  run after documented unit conversion and reported separately. **Never for training or for 3-class claims.**

## 6. Operational risks found

| Risk | Where | Action |
|---|---|---|
| `shutil.rmtree(OUT)` runs before the inputs are checked: rerunning without `data/interim` **deletes the tracked `data/dataset/ultrasound`** and then crashes | `04_build_ultrasound_final.py` (and `02_*` for `data/interim`) | Guard added: check inputs first and require `--force` when the output exists |
| Training silently overwrites artifacts | both training scripts | Refuse to overwrite unless `--overwrite` is given |
| README has a UTF-16 fragment appended (`# \0L\0i\0v\0e\0r...`) | `README.md` | Removed |
| Artifacts are not tied to their data or code | training scripts | A model card is written next to each artifact (sha256, git commit, library versions, data fingerprint) |
| Experiment output overwritten on rerun | `ultrasound_fixes.py` writes `ultrasound_fixes_dev.csv` | Documented. Left as is: rerunning reproduces the same file |
| Inference preprocessing must equal training preprocessing, but the image crop lives only inside a data-prep script | `04_build_ultrasound_final.py` | Moved into a shared module, with a test that the shared code reproduces the stored dataset PNGs byte for byte |

## 7. Decisions on architecture

* **Data stays where it is.** `data/dataset/` plays the role of "processed" and `manifest.csv` is the manifest.
  Moving 2,683 tracked images would add churn and risk for no benefit. The layout is documented instead.
* **Historical experiments stay in `training/experiments/`.** Their relative paths depend on that location. New
  evaluation tooling goes in `research/evaluation/`.
* **Artifacts move to `models/<modality>/`** with a `model_card.json`. `backend/models/` is kept empty for one
  release, with a pointer to the new location.
* **One installable package `src/liverguard/`** (config, schemas, preprocessing, inference, fusion, services). The
  backend and the training scripts import it. Nothing imports a training script at inference time.
* **No trained fusion.** A rule-based *consistency report* never outputs a fused diagnosis. Fusion methods plug in
  through a small interface, so a validated method could replace it later without changing the API.
* **FastAPI backend; plain HTML/CSS/JS frontend** served as static files. There is no build step and no Streamlit
  dependency, and the frontend only talks to the API.
* **No "confidence" or "uncertainty" fields.** Neither model has validated calibration. Outputs carry raw
  `class_scores` with an explicit `score_type`, and a `top_margin` that is described as a ranking gap, not a
  confidence.

## 8. Migration and implementation plan (as executed)

1. Foundation: `pyproject.toml` (src layout), `src/liverguard/{config,schemas,preprocessing,inference,fusion,services}`,
   `.gitignore` for large artifacts, README encoding fix.
2. Safety: guards in prep scripts 02/04; overwrite protection, model cards and `--out-dir models/<modality>` in the
   training scripts (the old path still works through `--out-dir`).
3. Inference: blood (units, validation, missing policy, the saved sklearn pipeline) and ultrasound (shared
   deterministic preprocessing, checkpoint loader, temperature from the checkpoint).
4. Evaluation: retrain the blood model here to check reproducibility. Train a CPU frozen-backbone ultrasound model
   *only as a clearly labelled demo artifact*. Evaluation scripts recompute metrics *through the inference path*.
5. Consistency engine and its documentation.
6. FastAPI app with routes, middleware, error handling and tests.
7. Static frontend.
8. Docs: README, HOW_TO_RUN, SETUP, DATA, METHODOLOGY, ARCHITECTURE, progress log.

Status on 2026-12-01: steps 1-8 done. The blood model reproduced exactly. 111 automated tests were written; all run
except one, which needs the trained ultrasound artifact (see `progress.txt`). Nothing has been committed.

Not done, and why: ILPD evaluation (needs a unit decision from the team); BEHSOF metadata (source not reachable);
completing the interrupted text-erasure experiment (a research choice, and the Byra hold-out half should stay
untouched until a variant is chosen); GPU fine-tuning (no GPU here); reproducing the reported 0.92/0.52 ultrasound
figures (artifact not in the repository; once copied in, `research/evaluation/evaluate_artifacts.py` checks it).
