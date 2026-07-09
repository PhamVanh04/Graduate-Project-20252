from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ============================================================
# CREDIT INPUT
# ============================================================

class RawInput(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float
    age: float

    NumberOfTime30_59DaysPastDueNotWorse: float = Field(
        alias="NumberOfTime30-59DaysPastDueNotWorse"
    )

    DebtRatio: float
    MonthlyIncome: Optional[float] = None

    NumberOfOpenCreditLinesAndLoans: float
    NumberOfTimes90DaysLate: float
    NumberRealEstateLoansOrLines: float

    NumberOfTime60_89DaysPastDueNotWorse: float = Field(
        alias="NumberOfTime60-89DaysPastDueNotWorse"
    )

    NumberOfDependents: Optional[float] = None

    class Config:
        populate_by_name = True
        allow_population_by_field_name = True


# ============================================================
# PREDICTION
# ============================================================

class PredictionResponse(BaseModel):
    prob_default: float
    risk_score: int
    risk_band: str
    lgbm_prob_default: Optional[float] = None
    lgbm_risk_score: Optional[int] = None
    lgbm_risk_band: Optional[str] = None
    calibrated_prob_default: Optional[float] = None
    calibrated_risk_score: Optional[int] = None
    calibrated_risk_band: Optional[str] = None
    calibration_delta_prob: Optional[float] = None
    calibration_delta_score: Optional[int] = None
    calibration_applied: bool = False
    shap_contribs: List[Dict[str, Any]]
    top_negative_approval: List[str]


# ============================================================
# QUESTIONS
# ============================================================

class QuestionRequest(BaseModel):
    raw_input: Dict[str, Any]
    shap_contribs: List[Dict[str, Any]]


class QuestionResponse(BaseModel):
    questions: List[Dict[str, Any]]


# ============================================================
# UPDATE
# ============================================================

class UpdateRequest(BaseModel):
    raw_input: Dict[str, Any]
    answers: Dict[str, Dict[str, Any]]
    shap_contribs: List[Dict[str, Any]]


class UpdateResponse(BaseModel):
    updated_raw: Dict[str, Any]
    prediction: PredictionResponse
    explain: List[str]


# ============================================================
# RISK EXPLANATION
# ============================================================

class RiskExplanationRequest(BaseModel):
    raw_input: Dict[str, Any]
    prediction: Dict[str, Any]


class RiskExplanationResponse(BaseModel):
    report: str
    used_llm: bool = False
    fallback_used: bool = False
    error: Optional[str] = None


# ============================================================
# CHATBOT
# ============================================================

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: List[ChatMessage] = []
    top_k: int = 5


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
    route: str = "agent"
    agent_payload: Optional[Dict[str, Any]] = None
    state_updates: Optional[Dict[str, Any]] = None
