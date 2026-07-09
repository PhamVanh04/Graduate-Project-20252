from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from app.schemas.schema import (
    RawInput,
    PredictionResponse,
    QuestionRequest,
    QuestionResponse,
    RiskExplanationRequest,
    RiskExplanationResponse,
    UpdateRequest,
    UpdateResponse,
)

from app.credit_model.predictor_service import run_prediction
from app.services.shap_llm_explanation_service import explain_raw_shap_with_llm
from app.services.question_service import generate
from app.services.pipeline_service import update_and_predict
from app.question_engine.main_engine import generate_questions


logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================
# HELPERS
# ============================================================

def _dump_pydantic_model(model: Any, by_alias: bool = True) -> Dict[str, Any]:
    """
    Hỗ trợ cả Pydantic v1 và v2.

    Pydantic v2:
        model.model_dump()

    Pydantic v1:
        model.dict()
    """
    if hasattr(model, "model_dump"):
        return model.model_dump(by_alias=by_alias, exclude_none=False)

    return model.dict(by_alias=by_alias, exclude_none=False)


def _normalize_raw_keys(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chuẩn hóa key cho 2 feature có dấu '-' trong tên.

    Một số nơi gửi:
        NumberOfTime30_59DaysPastDueNotWorse

    Trong model/preprocessor cần:
        NumberOfTime30-59DaysPastDueNotWorse
    """
    key_map = {
        "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
    }

    normalized = {}

    for key, value in raw_input.items():
        normalized_key = key_map.get(key, key)
        normalized[normalized_key] = value

    return normalized


# ============================================================
# ROUTES
# ============================================================

@router.get("/health")
def credit_health_check():
    return {
        "status": "ok",
        "module": "credit",
    }


@router.post("/predict", response_model=PredictionResponse)
def predict_api(data: RawInput):
    """
    Dự đoán rủi ro tín dụng.

    Input:
        10 raw fields gốc của Give Me Some Credit.

    Output:
        - prob_default
        - risk_score
        - risk_band
        - shap_contribs
        - top_negative_approval
    """
    try:
        raw_input = _dump_pydantic_model(data, by_alias=True)
        raw_input = _normalize_raw_keys(raw_input)

        prediction = run_prediction(raw_input)

        return prediction

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Predict API failed")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi predict: {type(e).__name__}: {e}",
        )


@router.post("/questions", response_model=QuestionResponse)
def questions_api(req: QuestionRequest):
    """
    Sinh câu hỏi thẩm định động từ SHAP.

    Input:
        - raw_input
        - shap_contribs

    Output:
        - questions
    """
    try:
        raw_input = _normalize_raw_keys(req.raw_input)

        question_blocks = generate(
            raw_input=raw_input,
            shap_contribs=req.shap_contribs,
        )

        return {
            "questions": question_blocks,
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Questions API failed")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi sinh câu hỏi: {type(e).__name__}: {e}",
        )


@router.post("/risk-explanation", response_model=RiskExplanationResponse)
def risk_explanation_api(req: RiskExplanationRequest):
    """
    Create a risk explanation report from an existing prediction and raw SHAP.

    This endpoint calls the SHAP explanation service directly instead of going
    through the chatbot/RAG router. The LLM prompt remains in
    shap_llm_explanation_service.py.
    """
    try:
        raw_input = _normalize_raw_keys(req.raw_input)

        result = explain_raw_shap_with_llm(
            prediction=req.prediction,
            raw_input=raw_input,
        )

        if result.get("status") != "success" or not result.get("explanation"):
            raise HTTPException(
                status_code=500,
                detail=(
                    result.get("error")
                    or "Khong tao duoc bao cao giai thich SHAP."
                ),
            )

        return {
            "report": str(result.get("explanation") or ""),
            "used_llm": bool(result.get("used_llm", False)),
            "fallback_used": bool(result.get("fallback_used", False)),
            "error": result.get("error"),
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Risk explanation API failed")
        raise HTTPException(
            status_code=500,
            detail=f"Loi khi tao bao cao giai thich SHAP: {type(e).__name__}: {e}",
        )


@router.post("/update", response_model=UpdateResponse)
def update_api(req: UpdateRequest):
    """
    Cập nhật hồ sơ sau khi khách hàng trả lời câu hỏi và chạy lại mô hình.

    Input:
        - raw_input
        - answers
        - shap_contribs

    Output:
        - updated_raw
        - prediction
        - explain
    """
    try:
        raw_input = _normalize_raw_keys(req.raw_input)

        # Sinh lại question_blocks từ raw_input + shap_contribs.
        # Cách này đảm bảo backend có đúng format block để apply_answers.
        question_blocks = generate_questions(
            raw_input=raw_input,
            shap_contribs=req.shap_contribs,
            top_k=10,
        )

        updated_raw, prediction, explain = update_and_predict(
            raw_input=raw_input,
            answers=req.answers,
            question_blocks=question_blocks,
        )

        updated_raw = _normalize_raw_keys(updated_raw)

        return {
            "updated_raw": updated_raw,
            "prediction": prediction,
            "explain": explain,
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Update API failed")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi update và predict lại: {type(e).__name__}: {e}",
        )
