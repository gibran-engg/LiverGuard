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
ULTRASOUND_CLASSES = ("Normal", "Fatty Liver", "Cirrhosis")   # no Hepatitis ultrasound data exists
SHARED_CLASSES = ("Normal", "Fatty Liver", "Cirrhosis")       # the labels both models can output
