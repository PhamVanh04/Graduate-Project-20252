# src/agents/credit_agent.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.tools.credit_tools import (
    assess_credit_risk_tool,
    get_top_risk_factors_tool,
    validate_credit_input_tool,
)

from app.tools.question_tools import (
    generate_questions_from_prediction_tool,
    apply_credit_answers_tool,
)

from app.services.shap_llm_explanation_service import (
    explain_raw_shap_text,
    ShapLLMExplanationConfig,
)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class CreditAgentConfig:
    """
    Cấu hình Credit Agent.
    """
    default_question_top_k: int = 10
    auto_generate_questions: bool = True
    reassess_after_answers: bool = True
    include_full_prediction: bool = True
    include_question_blocks: bool = True
    max_top_factors: int = 10

    # LLM explanation config
    # Nếu True, agent sẽ dùng Qwen Colab để diễn giải SHAP thay vì chỉ trả rule-based answer.
    use_llm_shap_explanation: bool = True
    llm_top_adverse_k: int = 5
    llm_top_positive_k: int = 3

    # Giữ lại câu trả lời rule-based để debug/so sánh với câu trả lời từ LLM.
    include_rule_based_answer: bool = True
    include_explanation_meta: bool = True


# ============================================================
# DISPLAY HELPERS
# ============================================================

FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Tỷ lệ sử dụng hạn mức tín dụng",
    "age": "Tuổi khách hàng",
    "NumberOfTime30-59DaysPastDueNotWorse": "Số lần trễ hạn 30-59 ngày",
    "NumberOfTime60-89DaysPastDueNotWorse": "Số lần trễ hạn 60-89 ngày",
    "NumberOfTimes90DaysLate": "Số lần trễ hạn từ 90 ngày trở lên",
    "DebtRatio": "Tỷ lệ nợ",
    "MonthlyIncome": "Thu nhập hàng tháng",
    "NumberOfOpenCreditLinesAndLoans": "Số khoản vay/hạn mức đang mở",
    "NumberRealEstateLoansOrLines": "Số khoản vay bất động sản",
    "NumberOfDependents": "Số người phụ thuộc",

    "TotalPastDueIncidents": "Tổng số lần trễ hạn",
    "SevereDelinquencyRatio": "Tỷ lệ trễ hạn nghiêm trọng",
    "HighUtilizationFlag": "Cờ sử dụng hạn mức cao",
    "HasSevereDelinquency": "Cờ có trễ hạn nghiêm trọng",
    "LowIncomeFlag": "Cờ thu nhập thấp",
    "MultipleDelinquencyFlag": "Cờ nhiều lần trễ hạn",
    "DisposableIncome": "Thu nhập khả dụng",
    "DisposableIncome_negative": "Cờ thu nhập khả dụng âm",
}


RISK_BAND_LABELS = {
    "LOW": "Thấp",
    "MEDIUM": "Trung bình",
    "HIGH": "Cao",
    "VERY_HIGH": "Rất cao",
}


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def risk_band_label(risk_band: Optional[str]) -> str:
    if not risk_band:
        return "Không xác định"

    return RISK_BAND_LABELS.get(str(risk_band), str(risk_band))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def format_top_factors(
    factors: List[Dict[str, Any]],
    max_items: int = 5,
) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa top SHAP factors để UI/Agent dễ dùng.
    """
    output = []

    for item in factors[:max_items]:
        feature = item.get("feature")
        shap_value = _safe_float(item.get("shap"))
        value = item.get("value")

        output.append({
            "feature": feature,
            "feature_label": feature_label(feature),
            "value": value,
            "shap": shap_value,
            "effect": item.get("effect"),
            "abs_shap": abs(shap_value),
            "direction_vi": (
                "Làm giảm khả năng được phê duyệt"
                if shap_value < 0
                else "Làm tăng khả năng được phê duyệt"
            ),
        })

    return output


def build_credit_answer_text(
    prediction_result: Dict[str, Any],
    question_result: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Tạo câu trả lời nghiệp vụ rule-based cho kết quả đánh giá tín dụng.
    Hàm này vẫn được giữ lại làm fallback/debug khi Qwen Colab lỗi.
    """
    if prediction_result.get("status") != "success":
        return (
            "Không thể đánh giá rủi ro tín dụng cho hồ sơ hiện tại. "
            f"Lỗi: {prediction_result.get('error')}"
        )

    risk_score = prediction_result.get("risk_score")
    risk_band = prediction_result.get("risk_band")
    prob_default = prediction_result.get("prob_default")
    top_factors = prediction_result.get("top_shap_contribs", [])

    lines = []

    lines.append("### Kết quả đánh giá rủi ro tín dụng")
    lines.append(
        f"- **Mức rủi ro:** {risk_band_label(risk_band)}"
    )
    lines.append(
        f"- **Risk score:** {risk_score}/100"
    )

    if prob_default is not None:
        lines.append(
            f"- **Xác suất vỡ nợ dự đoán:** {float(prob_default):.4f}"
        )

    lines.append("")

    negative_factors = [
        f for f in top_factors
        if _safe_float(f.get("shap")) < 0
    ]

    if negative_factors:
        lines.append("### Các yếu tố bất lợi chính")

        for idx, item in enumerate(negative_factors[:5], start=1):
            feature = item.get("feature")
            value = item.get("value")
            shap_value = _safe_float(item.get("shap"))

            lines.append(
                f"{idx}. **{feature_label(feature)}**: "
                f"giá trị hiện tại = `{value}`, "
                f"SHAP = `{shap_value:.4f}`. "
                f"Yếu tố này đang làm giảm khả năng được phê duyệt."
            )
    else:
        lines.append("### Các yếu tố bất lợi chính")
        lines.append(
            "Chưa phát hiện yếu tố SHAP âm nổi bật làm giảm khả năng phê duyệt."
        )

    lines.append("")

    lines.append("### Gợi ý cho cán bộ thẩm định")
    lines.append(
        "- Ưu tiên xác minh các yếu tố bất lợi có SHAP âm lớn nhất."
    )
    lines.append(
        "- Làm rõ nguyên nhân của các biến liên quan đến lịch sử trễ hạn, "
        "tỷ lệ nợ và mức sử dụng hạn mức tín dụng."
    )
    lines.append(
        "- Đối chiếu thông tin khách hàng cung cấp với hồ sơ chứng minh như sao kê, "
        "hợp đồng lao động, CIC hoặc chứng từ thu nhập."
    )

    if question_result and question_result.get("status") == "success":
        num_blocks = question_result.get("num_question_blocks", 0)
        lines.append(
            f"- Hệ thống đã sinh **{num_blocks} nhóm câu hỏi bổ sung** "
            "để hỗ trợ quá trình phỏng vấn và xác minh hồ sơ."
        )

    lines.append("")
    lines.append(
        "> Lưu ý: Kết quả mô hình chỉ đóng vai trò hỗ trợ ra quyết định. "
        "Cán bộ thẩm định cần kết hợp thêm hồ sơ pháp lý, chứng từ thu nhập, "
        "lịch sử tín dụng và chính sách tín dụng nội bộ."
    )

    return "\n".join(lines)


def build_llm_shap_explanation(
    prediction_result: Dict[str, Any],
    raw_input: Dict[str, Any],
    agent_config: CreditAgentConfig,
    fallback_answer: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Gọi shap_llm_explanation_service.py để đưa raw SHAP qua Qwen Colab.

    Lưu ý:
    - Service sẽ tự đọc REMOTE_LLM_BASE_URL / USE_REMOTE_LLM từ .env.
    - Nếu Colab/ngrok/Qwen lỗi, service có fallback rule-based.
    - Hàm này trả về (answer, meta) để CreditAgent dễ debug.
    """
    if not agent_config.use_llm_shap_explanation:
        return fallback_answer or build_credit_answer_text(prediction_result), {
            "used_llm_shap_explanation": False,
            "reason": "disabled_by_config",
        }

    try:
        llm_config = ShapLLMExplanationConfig(
            top_adverse_k=agent_config.llm_top_adverse_k,
            top_positive_k=agent_config.llm_top_positive_k,
        )

        explanation = explain_raw_shap_text(
            prediction=prediction_result,
            raw_input=raw_input,
            config=llm_config,
        )

        if not isinstance(explanation, str) or not explanation.strip():
            raise RuntimeError("Empty explanation returned from SHAP LLM service.")

        return explanation.strip(), {
            "used_llm_shap_explanation": True,
            "llm_service": "shap_llm_explanation_service",
            "fallback_possible": True,
        }

    except Exception as exc:
        return fallback_answer or build_credit_answer_text(prediction_result), {
            "used_llm_shap_explanation": False,
            "fallback_used": True,
            "error": str(exc),
        }


def build_reassessment_text(
    before: Dict[str, Any],
    after: Dict[str, Any],
    explanations: Optional[List[str]] = None,
) -> str:
    """
    Tạo mô tả sau khi áp dụng câu trả lời và chạy lại model.
    """
    if before.get("status") != "success" or after.get("status") != "success":
        return "Không thể so sánh trước/sau do một trong hai lần dự đoán bị lỗi."

    before_score = before.get("risk_score")
    after_score = after.get("risk_score")
    before_band = before.get("risk_band")
    after_band = after.get("risk_band")

    delta = after_score - before_score

    if delta < 0:
        trend = f"giảm {abs(delta)} điểm"
    elif delta > 0:
        trend = f"tăng {delta} điểm"
    else:
        trend = "không thay đổi"

    lines = [
        f"Sau khi cập nhật câu trả lời, risk score {trend}: "
        f"từ {before_score}/100 ({risk_band_label(before_band)}) "
        f"sang {after_score}/100 ({risk_band_label(after_band)})."
    ]

    if explanations:
        lines.append("Các thay đổi đã áp dụng:")
        for e in explanations:
            lines.append(f"- {e}")

    return "\n".join(lines)


# ============================================================
# CREDIT AGENT
# ============================================================

class CreditAgent:
    """
    Agent chuyên xử lý:
    - đánh giá rủi ro tín dụng
    - lấy SHAP/top risk factors
    - sinh câu hỏi bổ sung
    - áp dụng câu trả lời
    - chạy lại dự đoán sau khi cập nhật thông tin
    """

    def __init__(self, config: Optional[CreditAgentConfig] = None):
        self.config = config or CreditAgentConfig()

    # --------------------------------------------------------
    # Core methods
    # --------------------------------------------------------

    def validate_input(
        self,
        raw_input: Dict[str, Any],
    ) -> Dict[str, Any]:
        return validate_credit_input_tool(raw_input)

    def assess(
        self,
        raw_input: Dict[str, Any],
        generate_questions: Optional[bool] = None,
        question_top_k: Optional[int] = None,
        explain_with_llm: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Chạy model tín dụng và có thể sinh câu hỏi bổ sung.

        explain_with_llm:
            - None: dùng theo self.config.use_llm_shap_explanation
            - True: gọi Qwen Colab để diễn giải SHAP
            - False: không gọi Qwen, chỉ dùng rule-based answer
        """
        generate_questions = (
            self.config.auto_generate_questions
            if generate_questions is None
            else generate_questions
        )

        explain_with_llm = (
            self.config.use_llm_shap_explanation
            if explain_with_llm is None
            else explain_with_llm
        )

        question_top_k = question_top_k or self.config.default_question_top_k

        validation = self.validate_input(raw_input)

        if validation.get("status") != "success":
            return {
                "agent": "credit_agent",
                "status": "error",
                "stage": "validation",
                "error": "Missing required input fields.",
                "validation": validation,
            }

        prediction = assess_credit_risk_tool(raw_input)

        if prediction.get("status") != "success":
            return {
                "agent": "credit_agent",
                "status": "error",
                "stage": "prediction",
                "prediction": prediction,
                "answer": build_credit_answer_text(prediction),
            }

        question_result = None

        if generate_questions:
            question_result = generate_questions_from_prediction_tool(
                raw_input=raw_input,
                prediction=prediction,
                top_k=question_top_k,
            )

        top_factors = format_top_factors(
            prediction.get("top_shap_contribs", []),
            max_items=self.config.max_top_factors,
        )

        rule_based_answer = build_credit_answer_text(
            prediction_result=prediction,
            question_result=question_result,
        )

        explanation_meta: Dict[str, Any] = {
            "used_llm_shap_explanation": False,
            "reason": "not_requested",
        }

        if explain_with_llm:
            answer, explanation_meta = build_llm_shap_explanation(
                prediction_result=prediction,
                raw_input=raw_input,
                agent_config=self.config,
                fallback_answer=rule_based_answer,
            )
        else:
            answer = rule_based_answer

        response = {
            "agent": "credit_agent",
            "status": "success",
            "stage": "assessed",
            "risk_score": prediction.get("risk_score"),
            "risk_band": prediction.get("risk_band"),
            "risk_band_vi": risk_band_label(prediction.get("risk_band")),
            "prob_default": prediction.get("prob_default"),
            "top_factors": top_factors,
            "answer": answer,
        }

        if self.config.include_rule_based_answer:
            response["rule_based_answer"] = rule_based_answer

        if self.config.include_explanation_meta:
            response["explanation_meta"] = explanation_meta

        if self.config.include_full_prediction:
            response["prediction"] = prediction

        if question_result is not None:
            response["question_result"] = question_result

            if self.config.include_question_blocks:
                response["question_blocks"] = question_result.get("question_blocks", [])

        return response

    def generate_questions(
        self,
        raw_input: Dict[str, Any],
        prediction: Optional[Dict[str, Any]] = None,
        question_top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Sinh câu hỏi bổ sung.
        Nếu chưa có prediction thì agent tự chạy model trước.
        """
        question_top_k = question_top_k or self.config.default_question_top_k

        if prediction is None:
            assessed = self.assess(
                raw_input=raw_input,
                generate_questions=False,
                explain_with_llm=False,
            )

            if assessed.get("status") != "success":
                return assessed

            prediction = assessed.get("prediction")

        question_result = generate_questions_from_prediction_tool(
            raw_input=raw_input,
            prediction=prediction,
            top_k=question_top_k,
        )

        return {
            "agent": "credit_agent",
            "status": question_result.get("status"),
            "stage": "questions_generated",
            "question_result": question_result,
            "question_blocks": question_result.get("question_blocks", []),
        }

    def apply_answers(
        self,
        raw_input: Dict[str, Any],
        question_blocks: List[Dict[str, Any]],
        answers: Dict[str, Dict[str, Any]],
        reassess: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Áp dụng câu trả lời vào raw_input.
        Nếu reassess=True thì chạy lại model sau cập nhật.
        """
        reassess = (
            self.config.reassess_after_answers
            if reassess is None
            else reassess
        )

        before_prediction = assess_credit_risk_tool(raw_input)

        applied = apply_credit_answers_tool(
            raw_input=raw_input,
            question_blocks=question_blocks,
            answers=answers,
        )

        if applied.get("status") != "success":
            return {
                "agent": "credit_agent",
                "status": "error",
                "stage": "apply_answers",
                "apply_result": applied,
            }

        updated_raw = applied.get("updated_raw", raw_input)

        response = {
            "agent": "credit_agent",
            "status": "success",
            "stage": "answers_applied",
            "updated_raw": updated_raw,
            "audit": applied.get("audit", []),
            "explanations": applied.get("explanations", []),
            "apply_result": applied,
        }

        if reassess:
            after_prediction = assess_credit_risk_tool(updated_raw)

            response["before_prediction"] = before_prediction
            response["after_prediction"] = after_prediction
            response["answer"] = build_reassessment_text(
                before=before_prediction,
                after=after_prediction,
                explanations=applied.get("explanations", []),
            )

        return response

    def run(
        self,
        user_query: str,
        raw_input: Optional[Dict[str, Any]] = None,
        prediction: Optional[Dict[str, Any]] = None,
        question_blocks: Optional[List[Dict[str, Any]]] = None,
        answers: Optional[Dict[str, Dict[str, Any]]] = None,
        question_top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Hàm tổng quát cho chatbot gọi.

        Logic:
        - Nếu có answers + question_blocks -> apply answers + reassess
        - Nếu query yêu cầu sinh câu hỏi -> generate questions
        - Mặc định -> assess credit risk + generate questions
        """
        q = (user_query or "").lower()

        if raw_input is None:
            return {
                "agent": "credit_agent",
                "status": "error",
                "stage": "missing_raw_input",
                "error": "raw_input is required for CreditAgent.",
                "answer": (
                    "Hiện chưa có hồ sơ tín dụng trong phiên làm việc. "
                    "Vui lòng nhập hồ sơ ở trang Credit Assessment trước, "
                    "hoặc cung cấp đủ dữ liệu hồ sơ để hệ thống đánh giá."
                ),
            }

        if answers and question_blocks:
            return self.apply_answers(
                raw_input=raw_input,
                question_blocks=question_blocks,
                answers=answers,
                reassess=True,
            )

        question_terms = [
            "sinh câu hỏi",
            "sinh ra câu hỏi",
            "sinh ra một số câu hỏi",
            "tạo câu hỏi",
            "tạo một số câu hỏi",
            "hỏi khách hàng",
            "câu hỏi cho khách hàng",
            "câu hỏi thẩm định",
            "câu hỏi bổ sung",
            "cần hỏi gì",
            "nên hỏi gì",
            "phỏng vấn khách hàng",
            "xác minh khách hàng",
            "quiz",
        ]

        if any(term in q for term in question_terms):
            return self.generate_questions(
                raw_input=raw_input,
                prediction=prediction,
                question_top_k=question_top_k,
            )

        return self.assess(
            raw_input=raw_input,
            generate_questions=self.config.auto_generate_questions,
            question_top_k=question_top_k,
            explain_with_llm=True,
        )


# ============================================================
# SINGLETON HELPERS
# ============================================================

_DEFAULT_CREDIT_AGENT: Optional[CreditAgent] = None


def get_credit_agent(
    config: Optional[CreditAgentConfig] = None,
    force_reload: bool = False,
) -> CreditAgent:
    global _DEFAULT_CREDIT_AGENT

    if _DEFAULT_CREDIT_AGENT is None or force_reload:
        _DEFAULT_CREDIT_AGENT = CreditAgent(config=config)

    return _DEFAULT_CREDIT_AGENT


def credit_agent_run(
    user_query: str,
    raw_input: Optional[Dict[str, Any]] = None,
    prediction: Optional[Dict[str, Any]] = None,
    question_blocks: Optional[List[Dict[str, Any]]] = None,
    answers: Optional[Dict[str, Dict[str, Any]]] = None,
    question_top_k: int = 10,
) -> Dict[str, Any]:
    return get_credit_agent().run(
        user_query=user_query,
        raw_input=raw_input,
        prediction=prediction,
        question_blocks=question_blocks,
        answers=answers,
        question_top_k=question_top_k,
    )
