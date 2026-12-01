"""Blood model inference: validated input -> the saved sklearn pipeline (impute -> log1p -> scale -> classifier).

The pipeline object saved by training/train_blood.py contains the imputer and scaler fitted on the training rows, so
inference applies exactly the training preprocessing; nothing is re-implemented here.
"""
from __future__ import annotations

import warnings as _warnings

from ..config.constants import BLOOD_CLASSES, BLOOD_FEATURES, BLOOD_FIELDS
from ..errors import InferenceError, ModelUnavailableError
from ..preprocessing.blood import prepare_blood_input
from ..schemas.blood import BloodInput
from ..schemas.predictions import Issue, ModelPrediction
from .base import BaseModelService

_KEY_TO_FIELD = {v["key"]: k for k, v in BLOOD_FIELDS.items()}


class BloodModelService(BaseModelService):
    modality = "blood"
    supported_classes = BLOOD_CLASSES
    score_type = "uncalibrated_model_score"

    def __init__(self, artifact_path, max_missing: int = 1):
        super().__init__(artifact_path)
        self.max_missing = max_missing
        self.model = None
        self.classes: list[str] = []

    def _load(self) -> None:
        try:
            import joblib
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter("always")
                obj = joblib.load(self.artifact_path)     # pickle: only ever load local, trusted artifacts
        except Exception as e:  # noqa: BLE001 - any unpickling failure means "unavailable"
            raise ModelUnavailableError(f"Blood model could not be loaded ({type(e).__name__}: {e}).") from None
        for w in caught:
            if "InconsistentVersion" in type(w.message).__name__ or "version" in str(w.message).lower():
                self.load_warnings.append(f"scikit-learn version differs from the one that saved the model: "
                                          f"{str(w.message).splitlines()[0]}")
        if not isinstance(obj, dict) or not {"model", "classes", "features"} <= set(obj):
            raise ModelUnavailableError("Blood artifact has an unexpected format (expected dict with model/classes/"
                                        "features, as saved by training/train_blood.py).")
        if tuple(obj["features"]) != BLOOD_FEATURES:
            raise ModelUnavailableError(f"Blood artifact expects features {obj['features']}, not {BLOOD_FEATURES}.")
        if not set(obj["classes"]) <= set(BLOOD_CLASSES) or not hasattr(obj["model"], "predict_proba"):
            raise ModelUnavailableError(f"Blood artifact has unexpected classes {obj['classes']}.")
        self.model, self.classes = obj["model"], [str(c) for c in obj["model"].classes_]

    def predict(self, inp: BloodInput) -> ModelPrediction:
        self.ensure_loaded()
        training_ranges = (self.card or {}).get("training_ranges")
        prepared = prepare_blood_input(inp, self.max_missing, training_ranges)
        X = prepared.to_frame()
        try:
            proba = self.model.predict_proba(X)[0]
        except Exception as e:  # noqa: BLE001
            raise InferenceError(f"Blood model failed while predicting ({type(e).__name__}).") from None
        scores = {c: float(p) for c, p in zip(self.classes, proba)}

        warns: list[Issue] = list(prepared.warnings)
        imputed = {}
        if prepared.missing:
            imp = getattr(self.model, "named_steps", {}).get("simpleimputer")
            stats = dict(zip(BLOOD_FEATURES, imp.statistics_)) if imp is not None else {}
            by_class = (self.card or {}).get("missing_in_training_by_class") or {}
            sick_only = by_class and not by_class.get("Normal")
            note = (" In the training data, missing values occurred only in "
                    + ", ".join(f"{c} ({n} rows)" for c, n in by_class.items() if n)
                    + "; filling them with the (mostly Normal) training median can pull the scores towards Normal."
                    ) if sick_only else ""
            for fname in prepared.missing:
                key = BLOOD_FIELDS[fname]["key"]
                val = stats.get(key)
                imputed[fname] = None if val is None else round(float(val), 4)
                warns.append(Issue(code="value_imputed", field=fname,
                                   message=f"{BLOOD_FIELDS[fname]['label']} was missing and was filled with the training "
                                           f"median ({imputed[fname]:g} {BLOOD_FIELDS[fname]['unit']}).{note}"))
        if prepared.conversions:
            warns.append(Issue(code="unit_converted", message="Some values were converted to the training units: "
                               + "; ".join(f"{BLOOD_FIELDS[f]['label']} {c['original_value']:g} {c['from_unit']} -> "
                                           f"{c['converted_value']:g} {c['to_unit']}" for f, c in
                                           prepared.conversions.items())))
        meta = dict(artifact=self.artifact_path.name,
                    canonical_units={f: d["unit"] for f, d in BLOOD_FIELDS.items()},
                    unit_conversions=prepared.conversions, imputed_values=imputed,
                    preprocessing="saved sklearn pipeline: median imputation -> log1p(ALP, ALT, AST, bilirubin) -> "
                                  "standardisation (all fitted on training rows) -> classifier",
                    score_note=(self.card or {}).get(
                        "score_note", "Uncalibrated classifier scores; they are not probabilities of disease."),
                    evaluation_summary=(self.card or {}).get("evaluation_summary"))
        return self.ok_prediction(scores, warns, meta)
