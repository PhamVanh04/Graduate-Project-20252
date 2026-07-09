# src/tools/tool_schemas.py

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field


# ============================================================
# COMPATIBILITY HELPERS
# ============================================================

def model_to_dict(model: BaseModel, by_alias: bool = True) -> Dict[str, Any]:
    """
    Hỗ trợ cả Pydantic v1 và v2.
    """
    if hasattr(model, "model_dump"):
        return model.model_dump(by_alias=by_alias)

    return model.dict(by_alias=by_alias)


# ============================================================
# COMMON SCHEMAS
# ============================================================

class BaseToolArgs(BaseModel):
    """
    Base class cho tool args.
    """
    pass


class SearchArgs(BaseToolArgs):
    """
    Schema dùng cho search_banking_knowledge_tool.
    """
    query: str = Field(
        ...,
        description="Câu hỏi hoặc truy vấn cần tra cứu.",
        min_length=1,
    )

    top_k: int = Field(
        5,
        description="Số lượng nguồn/chunk cần lấy.",
        ge=1,
        le=20,
    )


class RetrieveContextArgs(BaseToolArgs):
    """
    Schema dùng cho retrieve_context_tool.
    """
    query: str = Field(
        ...,
        description="Câu hỏi hoặc truy vấn cần lấy context.",
        min_length=1,
    )

    collection: Literal[
        "auto",
        "legal",
        "fee_rate",
        "product",
        "table_row",
        "all",
    ] = Field(
        "auto",
        description="Collection cần truy vấn.",
    )

    top_k: int = Field(
        5,
        description="Số lượng nguồn/chunk cần lấy.",
        ge=1,
        le=20,
    )


# ============================================================
# CREDIT MODEL INPUT SCHEMA
# ============================================================

class CreditRawInput(BaseModel):
    """
    Schema 10 biến raw đầu vào của Give Me Some Credit.

    Lưu ý:
    - Với các biến có dấu '-' trong tên gốc, schema dùng tên Python hợp lệ:
      NumberOfTime30_59DaysPastDueNotWorse
      NumberOfTime60_89DaysPastDueNotWorse

    - credit_tools.py / predictor_service.py sẽ tự map về:
      NumberOfTime30-59DaysPastDueNotWorse
      NumberOfTime60-89DaysPastDueNotWorse
    """

    RevolvingUtilizationOfUnsecuredLines: float = Field(
        ...,
        description="Tỷ lệ sử dụng hạn mức tín dụng không có bảo đảm.",
        ge=0,
    )

    age: float = Field(
        ...,
        description="Tuổi khách hàng.",
        ge=0,
    )

    NumberOfTime30_59DaysPastDueNotWorse: float = Field(
        ...,
        description="Số lần trễ hạn 30-59 ngày.",
        ge=0,
    )

    DebtRatio: float = Field(
        ...,
        description="Tỷ lệ nợ trên thu nhập hoặc chỉ số nợ.",
        ge=0,
    )

    MonthlyIncome: Optional[float] = Field(
        None,
        description="Thu nhập hàng tháng. Có thể null nếu thiếu.",
    )

    NumberOfOpenCreditLinesAndLoans: float = Field(
        ...,
        description="Số lượng khoản vay hoặc hạn mức tín dụng đang mở.",
        ge=0,
    )

    NumberOfTimes90DaysLate: float = Field(
        ...,
        description="Số lần trễ hạn từ 90 ngày trở lên.",
        ge=0,
    )

    NumberRealEstateLoansOrLines: float = Field(
        ...,
        description="Số khoản vay hoặc hạn mức liên quan bất động sản.",
        ge=0,
    )

    NumberOfTime60_89DaysPastDueNotWorse: float = Field(
        ...,
        description="Số lần trễ hạn 60-89 ngày.",
        ge=0,
    )

    NumberOfDependents: Optional[float] = Field(
        None,
        description="Số người phụ thuộc. Có thể null nếu thiếu.",
    )

    def to_raw_dict(self) -> Dict[str, Any]:
        """
        Trả về dict dùng trực tiếp cho credit_tools.py.
        """
        return model_to_dict(self, by_alias=False)


class AssessCreditRiskArgs(BaseToolArgs):
    """
    Schema cho assess_credit_risk_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng gồm 10 biến đầu vào.",
    )


class ValidateCreditInputArgs(BaseToolArgs):
    """
    Schema cho validate_credit_input_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng cần kiểm tra.",
    )


class GetTopRiskFactorsArgs(BaseToolArgs):
    """
    Schema cho get_top_risk_factors_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng.",
    )

    top_k: int = Field(
        10,
        description="Số lượng yếu tố rủi ro cần lấy.",
        ge=1,
        le=20,
    )


# ============================================================
# SHAP / QUESTION SCHEMAS
# ============================================================

class ShapContribution(BaseModel):
    """
    Một dòng SHAP contribution.
    """
    feature: str = Field(
        ...,
        description="Tên feature.",
    )

    shap: float = Field(
        ...,
        description="Giá trị SHAP. Trong hệ thống này shap < 0 nghĩa là giảm khả năng approval.",
    )

    value: Any = Field(
        None,
        description="Giá trị feature của khách hàng.",
    )


class QuestionOption(BaseModel):
    """
    Option trong câu hỏi trắc nghiệm.
    """
    label: str = Field(
        ...,
        description="Nhãn câu trả lời.",
    )

    multiplier: Optional[float] = Field(
        None,
        description="Hệ số điều chỉnh feature nếu có.",
    )

    bonus: Optional[float] = Field(
        None,
        description="Bonus điều chỉnh feature nếu có.",
    )


class QuestionItem(BaseModel):
    """
    Một câu hỏi trong question block.
    """
    id: str = Field(
        ...,
        description="ID câu hỏi.",
    )

    question: str = Field(
        ...,
        description="Nội dung câu hỏi.",
    )

    type: Optional[str] = Field(
        None,
        description="Loại câu hỏi, ví dụ mcq hoặc text.",
    )

    options: Optional[List[QuestionOption]] = Field(
        None,
        description="Danh sách lựa chọn nếu là câu hỏi trắc nghiệm.",
    )


class QuestionBlock(BaseModel):
    """
    Một block câu hỏi ứng với một feature.
    """
    feature: str = Field(
        ...,
        description="Feature mà block câu hỏi đang kiểm tra.",
    )

    type: Optional[str] = Field(
        None,
        description="adjustable hoặc historical.",
    )

    shap: Optional[float] = Field(
        None,
        description="SHAP value của feature.",
    )

    questions: List[QuestionItem] = Field(
        default_factory=list,
        description="Danh sách câu hỏi.",
    )


class GenerateCreditQuestionsArgs(BaseToolArgs):
    """
    Schema cho generate_credit_questions_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng.",
    )

    shap_contribs: List[ShapContribution] = Field(
        ...,
        description="Danh sách SHAP contribution từ model.",
    )

    top_k: int = Field(
        10,
        description="Số feature tối đa dùng để sinh câu hỏi.",
        ge=1,
        le=20,
    )


class GenerateQuestionsFromPredictionArgs(BaseToolArgs):
    """
    Schema cho generate_questions_from_prediction_tool.
    Dùng khi đã có output từ assess_credit_risk_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng.",
    )

    prediction: Dict[str, Any] = Field(
        ...,
        description="Output từ assess_credit_risk_tool.",
    )

    top_k: int = Field(
        10,
        description="Số feature tối đa dùng để sinh câu hỏi.",
        ge=1,
        le=20,
    )


class ApplyCreditAnswersArgs(BaseToolArgs):
    """
    Schema cho apply_credit_answers_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw ban đầu của khách hàng.",
    )

    question_blocks: List[Dict[str, Any]] = Field(
        ...,
        description="Danh sách question blocks đã sinh.",
    )

    answers: Dict[str, Dict[str, Any]] = Field(
        ...,
        description=(
            "Câu trả lời của khách hàng. "
            "Key thường là question id hoặc feature/question id tùy question engine."
        ),
    )


class RunQuestionFlowArgs(BaseToolArgs):
    """
    Schema cho run_question_flow_tool.
    """
    raw_input: CreditRawInput = Field(
        ...,
        description="Thông tin raw của khách hàng.",
    )

    shap_contribs: List[ShapContribution] = Field(
        ...,
        description="Danh sách SHAP contribution từ model.",
    )

    answers: Optional[Dict[str, Dict[str, Any]]] = Field(
        None,
        description="Câu trả lời của khách hàng nếu đã có.",
    )

    top_k: int = Field(
        10,
        description="Số feature tối đa dùng để sinh câu hỏi.",
        ge=1,
        le=20,
    )


# ============================================================
# TOOL RESPONSE SCHEMAS, OPTIONAL
# ============================================================

class SourceSummary(BaseModel):
    """
    Tóm tắt một nguồn retrieval.
    """
    source_id: Optional[str] = None
    rank: Optional[int] = None
    collection: Optional[str] = None
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    chunk_type: Optional[str] = None
    parent_heading: Optional[str] = None
    rerank_score: Optional[float] = None
    final_score: Optional[float] = None
    rrf_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    retriever: Optional[str] = None


class RetrievalToolResponse(BaseModel):
    """
    Response chuẩn cho retrieval tools.
    """
    tool_name: str
    status: str
    query: str
    requested_collection: Optional[str] = None
    resolved_collection: Optional[str] = None
    num_results: int = 0
    sources: List[SourceSummary] = Field(default_factory=list)
    context: Optional[str] = None
    results: Optional[List[Dict[str, Any]]] = None


class CreditRiskToolResponse(BaseModel):
    """
    Response chuẩn cho credit risk tool.
    """
    tool_name: str
    status: str
    prob_default: Optional[float] = None
    risk_score: Optional[int] = None
    risk_band: Optional[str] = None
    summary: Optional[str] = None
    top_negative_approval: List[str] = Field(default_factory=list)
    top_shap_contribs: List[Dict[str, Any]] = Field(default_factory=list)
    shap_contribs: Optional[List[Dict[str, Any]]] = None
    raw_input: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class QuestionToolResponse(BaseModel):
    """
    Response chuẩn cho question tools.
    """
    tool_name: str
    status: str
    num_question_blocks: int = 0
    question_summary: List[Dict[str, Any]] = Field(default_factory=list)
    question_blocks: List[Dict[str, Any]] = Field(default_factory=list)
    updated_raw: Optional[Dict[str, Any]] = None
    audit: List[Dict[str, Any]] = Field(default_factory=list)
    explanations: List[str] = Field(default_factory=list)
    error: Optional[str] = None


# ============================================================
# SCHEMA REGISTRY
# ============================================================

TOOL_ARG_SCHEMAS = {
    # Retrieval tools
    "search_banking_knowledge_tool": SearchArgs,
    "retrieve_context_tool": RetrieveContextArgs,

    # Credit tools
    "validate_credit_input_tool": ValidateCreditInputArgs,
    "assess_credit_risk_tool": AssessCreditRiskArgs,
    "get_top_risk_factors_tool": GetTopRiskFactorsArgs,

    # Question tools
    "generate_credit_questions_tool": GenerateCreditQuestionsArgs,
    "generate_questions_from_prediction_tool": GenerateQuestionsFromPredictionArgs,
    "apply_credit_answers_tool": ApplyCreditAnswersArgs,
    "run_question_flow_tool": RunQuestionFlowArgs,
}


def get_tool_arg_schema(tool_name: str):
    """
    Lấy schema class theo tên tool.
    """
    if tool_name not in TOOL_ARG_SCHEMAS:
        raise KeyError(f"Unknown tool schema: {tool_name}")

    return TOOL_ARG_SCHEMAS[tool_name]


def get_all_tool_arg_schemas() -> Dict[str, Any]:
    """
    Trả toàn bộ schema registry.
    """
    return TOOL_ARG_SCHEMAS


def validate_tool_args(tool_name: str, payload: Dict[str, Any]) -> BaseModel:
    """
    Validate payload đầu vào cho một tool.

    Example:
        args = validate_tool_args(
            "search_banking_knowledge_tool",
            {"query": "phí QLTK không hoạt động", "top_k": 3}
        )
    """
    schema = get_tool_arg_schema(tool_name)
    return schema(**payload)


def tool_args_to_dict(tool_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate và convert args thành dict.
    """
    model = validate_tool_args(tool_name, payload)
    return model_to_dict(model, by_alias=False)
