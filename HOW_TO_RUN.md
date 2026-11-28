# How to Run

Everything below is run from the **project root** (the folder containing `README.md`).

> Status: data preparation and the two training scripts are ready. The fusion step, backend API and frontend UI
> are not built yet (see `progress.txt`), so there is no way to make a prediction from the command line or a UI yet.
> The blood training has been run and tested. The ultrasound training has been tested on CPU with a tiny subset;
> its GPU path has not been run yet.

## 1. Requirements
- Python 3.11 or 3.12
- Git
- For the ultrasound model: an NVIDIA GPU with a recent driver (developed for an RTX 4050, 6 GB). Check with `nvidia-smi`.
  The blood model needs only a CPU.

## 2. Get the project
```bash
git clone <repository-url>
cd <repository-folder>
```
The repository already contains the final training data in `data/dataset/`. You do **not** need the original zips.

## 3. Create the environment
Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
Then install the libraries:
```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
The second line installs the CUDA build of PyTorch. If your Python version isn't supported there, copy the exact
command from https://pytorch.org/get-started/locally/.

Check that the GPU is visible:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
It should print `True` and your GPU name. If it prints `False`, you installed the CPU build: reinstall with the command above.

## 4. Train the blood model (CPU, seconds)
```bash
python training/train_blood.py
```
Creates in `backend/models/`:
- `blood_model.joblib` - the full pipeline (imputation, log transform, scaling, classifier)
- `blood_metrics.json` - cross-validation and held-out test results

## 5. Train the ultrasound model (GPU, roughly 10-20 minutes)
```bash
python training/train_ultrasound.py
```
Creates in `backend/models/`:
- `ultrasound_model.pt` - weights plus the preprocessing settings and calibration temperature
- `ultrasound_metrics.json` - validation, test and external-test results, broken down by scanner source
- `ultrasound_curves.png`, `ultrasound_confusion_test.png` - figures for the report

Useful options:

| Option | When to use it |
|---|---|
| `--batch-size 16` | "CUDA out of memory" on a 6 GB GPU |
| `--epochs 25` | Train longer (early stopping still applies) |
| `--no-amp` | Turn off mixed precision if you see numerical problems |
| `--freeze-backbone` | No GPU: trains only the final layer, fast but less accurate |

## 6. Read the results
Open the `*_metrics.json` files. Look at balanced accuracy and per-class recall, not plain accuracy: the classes are
imbalanced. The blood test set is tiny (5 Hepatitis, 6 Cirrhosis cases), so expect wide confidence intervals.
For ultrasound, check the `per_source` results as well as the overall numbers.

## 7. Optional: rebuild the dataset from the original downloads
Only needed if `data/dataset/` is missing or you want to reproduce the cleaning. Put the original zip files in
`data/zips/` (file names are listed in `data/prep/00_extract_zips.py`), then:
```bash
python data/prep/00_extract_zips.py
python data/prep/01_clean_blood.py
python data/prep/02_build_ultrasound_interim.py
python data/prep/03_build_bloodwork.py
python data/prep/04_build_ultrasound_final.py
```
Rebuilding needs about 5 GB of free disk space. The full cleaning rules are in `docs/DATA.md`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: torch` | Run the PyTorch install line in step 3 inside the activated environment |
| `torch.cuda.is_available()` is `False` | CPU build installed, or the NVIDIA driver is outdated: reinstall PyTorch (step 3) and update the driver |
| `CUDA out of memory` | Use `--batch-size 16` (or 8) and close other GPU programs |
| `FileNotFoundError ... manifest.csv` | `data/dataset/ultrasound/` is missing: pull the repo again or rebuild (step 7) |
| Windows: DataLoader errors or hangs | Add `--workers 0` to the ultrasound command |

## Where things are
- Project overview and layout: `README.md`
- Status and decisions: `progress.txt`
- Setup details: `docs/SETUP.md`
- Datasets and cleaning: `docs/DATA.md`
- Models and evaluation plan: `docs/METHODOLOGY.md`
