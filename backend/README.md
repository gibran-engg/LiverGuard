# backend

Loads the saved models from `models/`, applies the SAME preprocessing used in training
(`data/dataset/*/preprocessing.json`), runs both models, fuses them, and returns JSON:
per-model prediction + confidence, fused verdict, consistency flag, saved evaluation metrics.
Proposed stack: FastAPI. Not built yet.
