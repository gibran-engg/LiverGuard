"""Rule-based consistency report (method "rule_based_consistency", v2).

What it does, in full:
1. A modality takes part only if its status is "ok". Failures, rejected inputs and unavailable models are reported
   as such, never treated as predictions.
2. With two valid outputs it compares only the top-ranked classes. "Shared" means a class that BOTH loaded models can
   output (SHARED_CLASSES intersected with each prediction's supported_classes):
     both tops shared and equal     -> "consistent"
     both tops shared and different -> "disagreement"
     otherwise                      -> "not_directly_comparable" (one model has no such class, e.g. Hepatitis with
                                       an older 3-class ultrasound model)
   v1 used a fixed list without Hepatitis; v2 also compares Hepatitis when the ultrasound model has that class.
3. It flags a modality whose top-score gap is below a display threshold, and a modality whose output carries
   warnings (imputed values, extrapolation, missing model card...).
4. It never outputs a combined class ("combined_class" is always null) and never averages or multiplies scores:
   the scores are uncalibrated, come from models trained on different patients, and no paired data exist to fit
   or check a combination rule.
"""
from __future__ import annotations

from ..config.constants import SHARED_CLASSES
from ..schemas.predictions import ConsistencyReport, Issue, ModelPrediction, PredictionStatus
from .base import register

LIMITATIONS = [
    "No dataset links blood tests and ultrasound images of the same patient. This method has never been validated "
    "on paired data and has no measured diagnostic performance.",
    "The two models share the labels Normal, Fatty Liver and Cirrhosis, but these are defined differently in the "
    "source datasets (e.g. blood 'Normal' = blood donors, ultrasound 'Normal' = no fibrosis / no NAFLD).",
    "The blood model's Fatty Liver class was trained on synthetic rows sampled from published NAFLD statistics, "
    "not on real patients.",
    "Only top-ranked classes are compared. Scores are uncalibrated and are never combined numerically.",
    "Agreement does not confirm a condition and disagreement does not prove an error.",
]

_STATUS_TEXT = {
    PredictionStatus.not_provided: "not provided",
    PredictionStatus.rejected_input: "input rejected",
    PredictionStatus.unavailable: "model unavailable",
    PredictionStatus.error: "model error",
}


@register
class RuleBasedConsistency:
    name = "rule_based_consistency"
    version = "2"

    def __init__(self, low_margin_threshold: float = 0.2):
        self.low_margin_threshold = low_margin_threshold

    def evaluate(self, blood: ModelPrediction, ultrasound: ModelPrediction) -> ConsistencyReport:
        preds = {"blood": blood, "ultrasound": ultrasound}
        valid = {m: p for m, p in preds.items() if p.status == PredictionStatus.ok}
        flags: list[Issue] = []
        for m, p in preds.items():
            if p.status in (PredictionStatus.ok, PredictionStatus.not_provided):
                continue
            reason = "; ".join(e.message for e in p.errors) or _STATUS_TEXT[p.status]
            flags.append(Issue(code=f"{m}_{p.status.value}", field=m,
                               message=f"{m.capitalize()} result is not a valid prediction ({_STATUS_TEXT[p.status]}): "
                                       f"{reason}"))
        for m, p in valid.items():
            if p.top_margin is not None and p.top_margin < self.low_margin_threshold:
                flags.append(Issue(code="low_separation", field=m,
                                   message=f"{m.capitalize()} model: the top two scores differ by only "
                                           f"{p.top_margin:.2f} (display threshold {self.low_margin_threshold}, "
                                           f"not validated). The ranking is fragile."))
            if p.warnings:
                flags.append(Issue(code="has_warnings", field=m,
                                   message=f"{m.capitalize()} output carries {len(p.warnings)} warning(s); read them "
                                           f"before interpreting it."))

        tops = {m: (p.predicted_class if p.status == PredictionStatus.ok else None) for m, p in preds.items()}
        status, summary = self._decide(valid, preds)
        lim = LIMITATIONS + [f"The low-separation threshold ({self.low_margin_threshold}) is a hand-chosen display "
                             f"heuristic, not a validated decision threshold."]
        return ConsistencyReport(method=self.name, method_version=self.version, status=status, summary=summary,
                                 combined_class=None, modality_status={m: p.status for m, p in preds.items()},
                                 top_classes=tops, flags=flags, limitations=lim)

    @staticmethod
    def _decide(valid: dict, preds: dict) -> tuple[str, str]:
        if not valid:
            return ("no_valid_prediction",
                    "Neither model produced a valid prediction, so there is nothing to report or compare.")
        if len(valid) == 1:
            (m, p), = valid.items()
            other = "ultrasound" if m == "blood" else "blood"
            return ("single_modality",
                    f"Only the {m} model produced a valid output (top class: {p.predicted_class}). The {other} result is "
                    f"{_STATUS_TEXT[preds[other].status]}, so no cross-check is possible.")
        bp, up = valid["blood"], valid["ultrasound"]
        b, u = bp.predicted_class, up.predicted_class
        # Classes a model can output; an empty list (hand-built prediction) falls back to the static list.
        b_classes = set(bp.supported_classes or SHARED_CLASSES) | {b}
        u_classes = set(up.supported_classes or SHARED_CLASSES) | {u}
        shared = set(SHARED_CLASSES) & b_classes & u_classes
        if b in shared and u in shared:
            if b == u:
                return ("consistent",
                        f"Both models rank {b} highest. The models were trained on different patients and different "
                        f"label definitions, so this agreement is not independent confirmation.")
            return ("disagreement",
                    f"The models point in different directions: blood ranks {b} highest, ultrasound ranks {u} highest. "
                    f"The result is inconclusive.")
        notes = []
        if u not in shared:
            notes.append(f"the blood model has no '{u}' class, so it can neither support nor contradict the "
                         f"ultrasound result")
        if b not in shared:
            notes.append(f"the ultrasound model has no '{b}' class, so it can neither support nor contradict the "
                         f"blood result")
        return ("not_directly_comparable",
                f"Blood ranks {b} highest and ultrasound ranks {u} highest. These are not directly comparable: "
                + "; ".join(notes) + ".")
