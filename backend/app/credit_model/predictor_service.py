from __future__ import annotations

from typing import Any, Dict

from app.credit_model.predictor import CrediGuidePredictor
from app.credit_model.preprocessor import CrediGuidePreprocessor


# ============================================================
# LOAD MODEL ONCE
# ============================================================

predictor = CrediGuidePredictor("artifacts")
preprocessor = CrediGuidePreprocessor("artifacts")


# ============================================================
# HELPERS
# ============================================================

def normalize_keys(raw_input: Dict[str, Any]) -> Dict[str, Any]:

    key_map = {
        "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
    }

    normalized = {}

    for key, value in raw_input.items():
        normalized[key_map.get(key, key)] = value

    return normalized


# ============================================================
# PUBLIC SERVICE
# ============================================================

def run_prediction(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    normalized_input = normalize_keys(raw_input)

    features = preprocessor.transform_one(normalized_input)
    print("FEATURES AFTER PREPROCESS")
    for k, v in features.items():
        print(k, v)

    prediction = predictor.predict(
        features=features,
        raw_input=normalized_input,
    )

    return prediction