from __future__ import annotations

from typing import Any, Dict, List

from app.question_engine.main_engine import generate_questions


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

def generate(
    raw_input: Dict[str, Any],
    shap_contribs: List[Dict[str, Any]],
):
    raw_input = normalize_keys(raw_input)

    return generate_questions(
        raw_input=raw_input,
        shap_contribs=shap_contribs,
        top_k=10,
    )