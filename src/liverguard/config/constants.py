"""Fixed facts about the datasets and models. Change only together with the training data."""

# Blood model: feature keys as used in data/dataset/bloodwork and training/train_blood.py (order matters)
BLOOD_FEATURES = ("alb", "alp", "alt", "ast", "bil")

# Public API field name -> internal feature key, with display names and canonical (training) units.
# Units are INFERRED from value ranges: the UCI HCV page does not state them (see docs/DATA.md).
BLOOD_FIELDS = {
    "albumin":   dict(key="alb", label="Albumin",          unit="g/L"),
    "alp":       dict(key="alp", label="ALP",              unit="U/L"),
    "alt":       dict(key="alt", label="ALT (SGPT)",       unit="U/L"),
    "ast":       dict(key="ast", label="AST (SGOT)",       unit="U/L"),
    "bilirubin": dict(key="bil", label="Bilirubin (total)", unit="umol/L"),
}

BLOOD_CLASSES = ("Normal", "Fatty Liver", "Hepatitis", "Cirrhosis")  # Fatty Liver rows are SYNTHETIC (literature-based)
# Classes an ultrasound checkpoint may have. Hepatitis comes from 23 web images + augmented copies
# (data/prep/06_add_hepatitis_ultrasound.py); older 3-class checkpoints remain valid.
ULTRASOUND_CLASSES = ("Normal", "Fatty Liver", "Hepatitis", "Cirrhosis")
# Labels both models can output. The consistency check also intersects this with the classes of the models that are
# actually loaded, so a 3-class ultrasound checkpoint still makes Hepatitis "not directly comparable".
SHARED_CLASSES = ("Normal", "Fatty Liver", "Hepatitis", "Cirrhosis")

# Typical adult reference intervals in canonical units, for DISPLAY ONLY in the UI (where a value sits relative to a
# common lab range). They vary by laboratory, age and sex, and they are never passed to or used by the model.
BLOOD_REFERENCE_RANGES = {
    "albumin":   (35.0, 50.0),
    "alp":       (40.0, 130.0),
    "alt":       (7.0, 56.0),
    "ast":       (10.0, 40.0),
    "bilirubin": (3.0, 21.0),
}
