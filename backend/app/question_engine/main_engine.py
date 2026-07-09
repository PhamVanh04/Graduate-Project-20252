# main_engine.py

from typing import Dict, Any, List

from .feature_config import ADJUSTABLE, HISTORICAL

from .adjustable import (
    income,
    debt_ratio,
    utilization,
    open_credit,
    dependents,
)

from .historical import delinquency, age


DELINQUENCY_HISTORY_FEATURES = {
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
}


def _is_zero_value(value) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _should_skip_negative_feature(item: Dict[str, Any],
                                  raw_input: Dict[str, Any] | None = None) -> bool:
    feature = item.get("feature")

    if feature not in DELINQUENCY_HISTORY_FEATURES:
        return False

    value = item.get("value")
    if raw_input is not None and feature in raw_input:
        value = raw_input.get(feature)

    return _is_zero_value(value)


# =========================
# MODULE MAP
# =========================
MODULE_MAP = {
    # adjustable
    "income": income,
    "debt_ratio": debt_ratio,
    "utilization": utilization,
    "open_credit": open_credit,
    "dependents": dependents,

    # historical
    "delinquency": delinquency,
    "age": age,
}


# =========================
# STEP 1: SELECT TOP SHAP
# =========================
def select_top_features(shap_contribs: List[Dict],
                        raw_input: Dict[str, Any] | None = None,
                        top_k: int = 10):

    neg = []

    for item in shap_contribs or []:
        try:
            if float(item["shap"]) < 0 and not _should_skip_negative_feature(item, raw_input):
                neg.append(item)
        except:
            continue

    neg = sorted(neg, key=lambda x: abs(x["shap"]), reverse=True)

    return neg[:top_k]


# =========================
# STEP 2: GENERATE QUESTIONS
# =========================
def generate_questions(raw_input: Dict[str, Any],
                       shap_contribs: List[Dict],
                       top_k: int = 10):

    selected = select_top_features(shap_contribs, raw_input, top_k)

    results = []

    for item in selected:
        feat = item["feature"]
        shap_val = float(item["shap"])

        # -------------------------
        # ADJUSTABLE
        # -------------------------
        if feat in ADJUSTABLE:

            module_name = ADJUSTABLE[feat]
            module = MODULE_MAP[module_name]

            qs = module.build_questions(raw_input.get(feat, 0))

            results.append({
                "feature": feat,
                "type": "adjustable",
                "shap": shap_val,
                "questions": qs,
            })

        # -------------------------
        # HISTORICAL
        # -------------------------
        elif feat in HISTORICAL:

            module_name = HISTORICAL[feat]
            module = MODULE_MAP[module_name]

            qs = module.build_questions(feat, raw_input.get(feat))

            results.append({
                "feature": feat,
                "type": "historical",
                "shap": shap_val,
                "questions": qs,
            })

    return results


# =========================
# STEP 3: APPLY ANSWERS
# =========================
def apply_answers(raw_input: Dict[str, Any],
                  question_blocks: List[Dict],
                  answers: Dict[str, Dict]):

    """
    answers format:

    {
        "MonthlyIncome": {
            "income_level": 2,
            "income_side": 1,
            ...
        },
        "DebtRatio": {
            "payoff_soon": 1,
            ...
        }
    }
    """

    updated = dict(raw_input)
    audit = []

    for block in question_blocks:
        feat = block["feature"]
        ftype = block["type"]

        # -------------------------
        # ONLY UPDATE ADJUSTABLE
        # -------------------------
        if ftype != "adjustable":
            continue

        module_name = ADJUSTABLE.get(feat)
        module = MODULE_MAP[module_name]

        current_val = updated.get(feat, 0)

        feature_answers = answers.get(feat, {})

        new_val = module.apply(
            current_val,
            feature_answers,
            block["questions"]
        )

        updated[feat] = new_val

        audit.append({
            "feature": feat,
            "before": current_val,
            "after": new_val,
            "delta": new_val - current_val
        })

    return updated, audit


# =========================
# STEP 4: EXPLAIN CHANGES
# =========================
def explain_changes(audit: List[Dict]):

    explanations = []

    for item in audit:
        feat = item["feature"]
        before = item["before"]
        after = item["after"]

        if after < before:
            explanations.append(f"{feat} giảm ({before} → {after}) → giảm risk")

        elif after > before:
            explanations.append(f"{feat} tăng ({before} → {after}) → tăng risk")

    return explanations


# =========================
# FULL PIPELINE HELPER
# =========================
def run_question_flow(raw_input,
                     shap_contribs,
                     answers):

    # 1. generate questions
    q_blocks = generate_questions(raw_input, shap_contribs)

    # 2. apply answers
    updated_raw, audit = apply_answers(raw_input, q_blocks, answers)

    # 3. explanation
    explain = explain_changes(audit)

    return {
        "questions": q_blocks,
        "updated_raw": updated_raw,
        "audit": audit,
        "explain": explain,
    }
