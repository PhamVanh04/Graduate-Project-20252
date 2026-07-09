from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.credit_model.predictor import CrediGuidePredictor
from app.credit_model.preprocessor import CrediGuidePreprocessor
from app.question_engine.main_engine import apply_answers, explain_changes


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

def update_and_predict(
    raw_input: Dict[str, Any],
    answers: Dict[str, Dict[str, Any]],
    question_blocks: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """
    Cập nhật raw_input từ câu trả lời khách hàng rồi predict lại.
    """
    raw_input = normalize_keys(raw_input)

    updated_raw, audit = apply_answers(
        raw_input=raw_input,
        question_blocks=question_blocks,
        answers=answers,
    )

    updated_raw = normalize_keys(updated_raw)

    features = preprocessor.transform_one(updated_raw)

    prediction = predictor.predict(
        features=features,
        raw_input=updated_raw,
    )

    explain = explain_changes(audit)

    return updated_raw, prediction, explain