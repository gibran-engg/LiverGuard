# Setup (Windows + NVIDIA GPU, e.g. RTX 4050)

## 1. Prerequisites
- Python 3.11 or 3.12 (very new Python versions can lack PyTorch wheels)
- An up-to-date NVIDIA driver (check with `nvidia-smi`). The CUDA toolkit is NOT needed separately:
  the PyTorch wheel bundles the CUDA runtime.

## 2. Create the environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
(If `cu121` is not offered for your Python version, take the exact command from https://pytorch.org/get-started/locally/.)

## 3. Verify the GPU is visible
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `True NVIDIA GeForce RTX 4050 Laptop GPU`. If `False`, you installed the CPU build: reinstall with the command above.

## 4. Build the dataset (only needed if `data/dataset/` is missing)
```bash
python data/prep/00_extract_zips.py
python data/prep/01_clean_blood.py
python data/prep/02_build_ultrasound_interim.py
python data/prep/03_build_bloodwork.py
python data/prep/04_build_ultrasound_final.py
```

## 5. Train
```bash
python training/train_blood.py
python training/train_ultrasound.py
```
The RTX 4050 has 6 GB of VRAM. If you ever see "CUDA out of memory": `--batch-size 16`.
Training prints one line per epoch; results land in `backend/models/`.
