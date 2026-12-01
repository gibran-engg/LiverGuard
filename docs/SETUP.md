# Setup notes

The step-by-step guide is [HOW_TO_RUN.md](../HOW_TO_RUN.md). This page records the environment details behind it.

## Verified environment (2026-12-01)

| Component | Version |
|---|---|
| OS | Windows 10 Pro (no NVIDIA GPU on this machine) |
| Python | 3.11.9 in `.venv` |
| PyTorch / torchvision | 2.15.0+cpu / 0.29.2+cpu |
| scikit-learn | 1.9.1 (the blood artifact must be loaded with the version that saved it; a mismatch is reported as a warning) |
| Other pins | `requirements.txt` |

The earlier GPU training runs (RTX 4050 laptop, CUDA build of PyTorch, mixed precision) were made on a different
machine. Their artifacts are not in this repository.

## GPU notes (ultrasound fine-tuning only)

- An up-to-date NVIDIA driver is enough: the CUDA runtime ships inside the PyTorch wheel.
- 6 GB of VRAM fits batch size 32 with mixed precision; use `--batch-size 16` if memory runs out.
- `torch.cuda.is_available()` must print `True`; if it prints `False`, the CPU build is installed.

## Package layout

`pip install -e .` (included in `requirements.txt`) installs `src/liverguard` in editable mode, so code changes take
effect without reinstalling. The training scripts also add `src/` to `sys.path` themselves, so they run even without
the install.

## Configuration

All runtime settings live in `src/liverguard/config/settings.py` and can be overridden with environment variables
named `LIVERGUARD_<FIELD>`. See [ARCHITECTURE.md](ARCHITECTURE.md#configuration).
