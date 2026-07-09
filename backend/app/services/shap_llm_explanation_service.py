# backend/app/services/shap_llm_explanation_service.py

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import requests


# Nếu backend chưa tự load .env thì đoạn này sẽ hỗ trợ load.
# Nếu project đã load .env ở app_config/main.py rồi thì đoạn này cũng không gây ảnh hưởng.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


logger = logging.getLogger(__name__)


# ============================================================
# ENV HELPERS
# ============================================================

def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}



def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default



def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


# ============================================================
# FEATURE LABELS - RAW FEATURES ONLY
# ============================================================

FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Tỷ lệ sử dụng hạn mức tín dụng",
    "age": "Tuổi khách hàng",
    "NumberOfTime30-59DaysPastDueNotWorse": "Số lần trễ hạn 30–59 ngày",
    "NumberOfTime60-89DaysPastDueNotWorse": "Số lần trễ hạn 60–89 ngày",
    "NumberOfTimes90DaysLate": "Số lần trễ hạn từ 90 ngày trở lên",
    "DebtRatio": "Tỷ lệ nợ trên thu nhập",
    "MonthlyIncome": "Thu nhập hàng tháng",
    "NumberOfOpenCreditLinesAndLoans": "Số khoản vay/hạn mức tín dụng đang mở",
    "NumberRealEstateLoansOrLines": "Số khoản vay hoặc hạn mức liên quan bất động sản",
    "NumberOfDependents": "Số người phụ thuộc",
}


DELINQUENCY_HISTORY_FEATURES = {
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
}


def _is_zero_value(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _is_zero_delinquency_feature(feature: str, value: Any) -> bool:
    return feature in DELINQUENCY_HISTORY_FEATURES and _is_zero_value(value)


def _approval_shap_for_display(feature: str, value: Any, shap_value: float) -> float:
    if _is_zero_delinquency_feature(feature, value) and shap_value < 0:
        return abs(shap_value)

    return shap_value


FEATURE_EXPLANATIONS = {
    "RevolvingUtilizationOfUnsecuredLines": (
        "Phản ánh mức độ khách hàng đang sử dụng hạn mức tín dụng không có tài sản bảo đảm, "
        "ví dụ thẻ tín dụng hoặc hạn mức tín dụng cá nhân."
    ),
    "age": (
        "Phản ánh độ tuổi của khách hàng, có thể liên quan đến độ ổn định tài chính, "
        "kinh nghiệm tín dụng và giai đoạn nghề nghiệp."
    ),
    "NumberOfTime30-59DaysPastDueNotWorse": (
        "Phản ánh số lần khách hàng từng trả chậm trong khoảng 30–59 ngày."
    ),
    "NumberOfTime60-89DaysPastDueNotWorse": (
        "Phản ánh số lần khách hàng từng trả chậm trong khoảng 60–89 ngày."
    ),
    "NumberOfTimes90DaysLate": (
        "Phản ánh số lần khách hàng từng trả chậm từ 90 ngày trở lên, "
        "đây thường là tín hiệu rủi ro tín dụng mạnh."
    ),
    "DebtRatio": (
        "Phản ánh mức độ gánh nặng nợ so với thu nhập hoặc khả năng chi trả của khách hàng."
    ),
    "MonthlyIncome": (
        "Phản ánh thu nhập hàng tháng của khách hàng, là cơ sở quan trọng để đánh giá khả năng trả nợ."
    ),
    "NumberOfOpenCreditLinesAndLoans": (
        "Phản ánh số lượng khoản vay hoặc hạn mức tín dụng khách hàng đang có."
    ),
    "NumberRealEstateLoansOrLines": (
        "Phản ánh số khoản vay hoặc hạn mức tín dụng liên quan đến bất động sản."
    ),
    "NumberOfDependents": (
        "Phản ánh số người phụ thuộc, có thể ảnh hưởng đến chi phí sinh hoạt và khả năng trả nợ."
    ),
}


RISK_BAND_LABELS = {
    "LOW": "Thấp",
    "MEDIUM": "Trung bình",
    "HIGH": "Cao",
    "VERY_HIGH": "Rất cao",
}


# ============================================================
# CONFIG
# ============================================================

@dataclass
class ShapLLMExplanationConfig:
    """
    Config phía backend cho service giải thích SHAP.

    Colab đã chịu trách nhiệm:
    - Load Qwen/Qwen2.5-14B-Instruct
    - Quantization 4-bit
    - Chạy FastAPI endpoint /generate

    Backend chỉ cần:
    - Biết URL Colab/ngrok
    - Gửi prompt sang /generate
    - Nhận answer trả về
    - Fallback rule-based nếu Colab lỗi
    """

    # SHAP context config
    top_adverse_k: int = 5
    top_positive_k: int = 3

    # Remote LLM config
    use_remote_llm: bool = True
    remote_llm_base_url: Optional[str] = None
    remote_generate_endpoint: str = "/generate"
    remote_health_endpoint: str = "/health"

    # Generation params gửi sang Colab API
    max_new_tokens: int = 1000
    temperature: float = 0.2
    top_p: float = 0.9

    # HTTP config
    timeout: int = 180
    api_key: Optional[str] = None

    # Fallback/debug
    enable_fallback: bool = True
    include_context_json_in_prompt: bool = True
    include_prompt_in_result: bool = False

    # Header ngrok
    extra_headers: Dict[str, str] = field(
        default_factory=lambda: {
            "ngrok-skip-browser-warning": "true"
        }
    )

    def __post_init__(self) -> None:
        """
        Đọc biến môi trường tại thời điểm khởi tạo object.

        File .env hiện tại của bạn đang dùng:
            REMOTE_LLM_BASE_URL=https://...
            USE_REMOTE_LLM=true
            LLM_TIMEOUT=180
            LLM_MAX_NEW_TOKENS=1000
            LLM_TEMPERATURE=0.2
            LLM_TOP_P=0.9
        """

        self.use_remote_llm = _env_bool(
            "USE_REMOTE_LLM",
            self.use_remote_llm,
        )

        if not self.remote_llm_base_url:
            self.remote_llm_base_url = (
                os.getenv("REMOTE_LLM_BASE_URL")
                or os.getenv("QWEN_COLAB_URL")
                or ""
            )

        self.remote_generate_endpoint = os.getenv(
            "REMOTE_LLM_GENERATE_ENDPOINT",
            self.remote_generate_endpoint,
        )

        self.remote_health_endpoint = os.getenv(
            "REMOTE_LLM_HEALTH_ENDPOINT",
            self.remote_health_endpoint,
        )

        self.max_new_tokens = _env_int(
            "LLM_MAX_NEW_TOKENS",
            self.max_new_tokens,
        )

        self.temperature = _env_float(
            "LLM_TEMPERATURE",
            self.temperature,
        )

        self.top_p = _env_float(
            "LLM_TOP_P",
            self.top_p,
        )

        self.timeout = _env_int(
            "LLM_TIMEOUT",
            self.timeout,
        )

        if not self.api_key:
            self.api_key = (
                os.getenv("REMOTE_LLM_API_KEY")
                or os.getenv("QWEN_COLAB_API_KEY")
                or None
            )


# ============================================================
# LLM PROTOCOL
# ============================================================

class LLMClientProtocol(Protocol):
    """
    Client LLM chỉ cần có hàm generate(prompt: str) -> str.
    """

    def generate(self, prompt: str) -> str:
        ...


# ============================================================
# QWEN COLAB HTTP CLIENT
# ============================================================

class QwenColabLLMClient:
    """
    Client gọi Qwen đang chạy trên Colab qua HTTP API.

    Colab server của bạn đang có endpoint:

        POST /generate

    Request:
        {
            "prompt": "...",
            "system_prompt": "...",
            "max_new_tokens": 1000,
            "temperature": 0.2,
            "top_p": 0.9
        }

    Response:
        {
            "answer": "...",
            "model_name": "Qwen/Qwen2.5-14B-Instruct"
        }
    """

    def __init__(
        self,
        base_url: str,
        generate_endpoint: str = "/generate",
        health_endpoint: str = "/health",
        timeout: int = 180,
        max_new_tokens: int = 1000,
        temperature: float = 0.2,
        top_p: float = 0.9,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")

        if not self.base_url:
            raise ValueError(
                "Thiếu REMOTE_LLM_BASE_URL hoặc QWEN_COLAB_URL. "
                "Ví dụ: REMOTE_LLM_BASE_URL=https://xxxx.ngrok-free.dev"
            )

        self.generate_endpoint = (
            generate_endpoint
            if generate_endpoint.startswith("/")
            else f"/{generate_endpoint}"
        )

        self.health_endpoint = (
            health_endpoint
            if health_endpoint.startswith("/")
            else f"/{health_endpoint}"
        )

        self.timeout = timeout
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.api_key = api_key
        self.extra_headers = extra_headers or {
            "ngrok-skip-browser-warning": "true"
        }

    @property
    def generate_url(self) -> str:
        return f"{self.base_url}{self.generate_endpoint}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}{self.health_endpoint}"

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        return headers

    def health_check(self) -> Dict[str, Any]:
        response = requests.get(
            self.health_url,
            headers=self._headers(),
            timeout=min(self.timeout, 30),
        )

        response.raise_for_status()
        return response.json()

    def generate(self, prompt: str) -> str:
        system_prompt = (
            "Bạn là CrediGuide, trợ lý hỗ trợ cán bộ thẩm định tín dụng. "
            "Trả lời bằng tiếng Việt, rõ ràng, dễ hiểu, đúng nghiệp vụ. "
            "Chỉ sử dụng thông tin được cung cấp trong prompt. "
            "Không tự bịa thêm dữ liệu. "
            "Không tự đưa ra quyết định phê duyệt hoặc từ chối hồ sơ."
        )

        payload = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }

        response = requests.post(
            self.generate_url,
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )

        response.raise_for_status()

        data = response.json()

        text = (
            data.get("answer")
            or data.get("text")
            or data.get("response")
            or data.get("output")
            or data.get("generated_text")
        )

        if isinstance(text, list):
            text = "\n".join(str(item) for item in text)

        if not text or not str(text).strip():
            raise RuntimeError(
                f"Remote Qwen API không trả về answer/text hợp lệ. Response: {data}"
            )

        return str(text).strip()


# ============================================================
# UTILS
# ============================================================

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default

        return float(value)

    except Exception:
        return default



def feature_label(feature: Optional[str]) -> str:
    if not feature:
        return "Không xác định"

    return FEATURE_LABELS.get(str(feature), str(feature))



def feature_explanation(feature: Optional[str]) -> str:
    if not feature:
        return ""

    return FEATURE_EXPLANATIONS.get(str(feature), "")



def risk_band_label(risk_band: Optional[str]) -> str:
    if not risk_band:
        return "Không xác định"

    return RISK_BAND_LABELS.get(str(risk_band), str(risk_band))



def _format_value(value: Any) -> Any:
    """
    Format nhẹ để đưa vào prompt, không thay đổi dữ liệu gốc.
    """

    if value is None:
        return None

    try:
        value_float = float(value)

        if abs(value_float) >= 1000:
            return f"{value_float:,.2f}"

        return round(value_float, 4)

    except Exception:
        return value



def _first_existing(
    item: Dict[str, Any],
    keys: List[str],
    default: Any = None,
) -> Any:
    for key in keys:
        if key in item and item.get(key) is not None:
            return item.get(key)

    return default


# ============================================================
# SHAP NORMALIZATION
# ============================================================

def extract_shap_contribs(prediction: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Hỗ trợ nhiều schema prediction:
    - prediction["shap_contribs"]
    - prediction["top_shap_contribs"]
    - prediction["top_factors"]

    Chỉ lấy list chứa dict. Nếu list chỉ chứa string thì bỏ qua.
    """

    if not isinstance(prediction, dict):
        return []

    candidate_keys = [
        "shap_contribs",
        "top_shap_contribs",
        "top_factors",
    ]

    for key in candidate_keys:
        value = prediction.get(key)

        if not isinstance(value, list) or not value:
            continue

        if any(isinstance(item, dict) for item in value):
            return value

    return []



def normalize_raw_shap_items(
    shap_contribs: List[Dict[str, Any]],
    raw_input: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa SHAP item về dạng dễ đưa cho Qwen.

    Quy ước CrediGuide:
    - shap < 0: làm giảm khả năng phê duyệt
    - shap > 0: hỗ trợ khả năng phê duyệt
    """

    normalized: List[Dict[str, Any]] = []
    raw_input = raw_input or {}

    for item in shap_contribs:
        if not isinstance(item, dict):
            continue

        feature = _first_existing(
            item,
            keys=["feature", "feature_name", "name", "raw_feature"],
        )

        if not feature:
            continue

        shap_value = _safe_float(
            _first_existing(
                item,
                keys=["shap", "shap_value", "contribution", "value_shap"],
                default=0.0,
            )
        )

        value = _first_existing(
            item,
            keys=["value", "feature_value", "raw_value"],
            default=raw_input.get(feature),
        )

        display_shap_value = _approval_shap_for_display(
            feature,
            value,
            shap_value,
        )

        normalized.append(
            {
                "feature": feature,
                "label": feature_label(feature),
                "value": value,
                "value_display": _format_value(value),
                "shap": round(display_shap_value, 6),
                "abs_shap": round(abs(display_shap_value), 6),
                "direction": (
                    "adverse"
                    if display_shap_value < 0
                    else "positive"
                    if display_shap_value > 0
                    else "neutral"
                ),
                "direction_vi": (
                    "Làm giảm khả năng phê duyệt"
                    if display_shap_value < 0
                    else "Hỗ trợ khả năng phê duyệt"
                    if display_shap_value > 0
                    else "Tác động trung tính"
                ),
                "display_direction_override": (
                    "positive_zero_delinquency"
                    if display_shap_value != shap_value
                    else None
                ),
                "business_meaning": feature_explanation(feature),
            }
        )

    normalized.sort(key=lambda x: x["abs_shap"], reverse=True)

    return normalized


# ============================================================
# CONTEXT BUILDER
# ============================================================

def build_shap_llm_context(
    prediction: Dict[str, Any],
    raw_input: Optional[Dict[str, Any]] = None,
    config: Optional[ShapLLMExplanationConfig] = None,
) -> Dict[str, Any]:
    """
    Tạo context gọn để đưa vào Qwen.
    Chỉ sử dụng SHAP của raw features, không đưa feature engineering vào prompt.
    """

    config = config or ShapLLMExplanationConfig()

    shap_contribs = extract_shap_contribs(prediction)
    normalized = normalize_raw_shap_items(
        shap_contribs=shap_contribs,
        raw_input=raw_input,
    )

    top_adverse = [
        item for item in normalized
        if item["direction"] == "adverse"
    ][: config.top_adverse_k]

    top_positive = [
        item for item in normalized
        if item["direction"] == "positive"
    ][: config.top_positive_k]

    model_context: Dict[str, Any] = {
        "risk_score": prediction.get("risk_score"),
        "risk_band": prediction.get("risk_band"),
        "risk_band_vi": risk_band_label(prediction.get("risk_band")),
        "prob_default": prediction.get("prob_default"),
        "shap_rule": {
            "negative": "SHAP âm nghĩa là yếu tố làm giảm khả năng phê duyệt.",
            "positive": "SHAP dương nghĩa là yếu tố hỗ trợ khả năng phê duyệt.",
        },
        "top_adverse_factors": top_adverse,
        "top_positive_factors": top_positive,
    }

    if raw_input is not None:
        model_context["raw_input"] = {
            key: _format_value(value)
            for key, value in raw_input.items()
        }

    return model_context


# ============================================================
# PROMPT BUILDER
# ============================================================

def build_shap_explanation_prompt(
    model_context: Dict[str, Any],
    config: Optional[ShapLLMExplanationConfig] = None,
) -> str:
    """
    Prompt ràng buộc Qwen chỉ diễn giải, không tự bịa và không tự quyết định.

    Lưu ý:
    Không dùng markdown code fence kiểu ```json trong prompt,
    vì khi hiển thị toàn bộ file trong ChatGPT, nó có thể làm vỡ code block.
    """

    config = config or ShapLLMExplanationConfig()

    context_json = json.dumps(
        model_context,
        ensure_ascii=False,
        indent=2,
    )

    if config.include_context_json_in_prompt:
        context_part = f"""
Dữ liệu mô hình ở dạng JSON:

--- BEGIN MODEL JSON ---
{context_json}
--- END MODEL JSON ---
"""
    else:
        context_part = f"Dữ liệu mô hình: {context_json}"

    prompt = f"""
Bạn là trợ lý hỗ trợ cán bộ thẩm định tín dụng.

Nhiệm vụ:
Diễn giải kết quả mô hình dự đoán rủi ro tín dụng bằng tiếng Việt dễ hiểu,
ngắn gọn và có tính nghiệp vụ.

Quy tắc bắt buộc:
1. Không được thay đổi risk score, risk band, xác suất vỡ nợ hoặc giá trị SHAP.
2. Không được tự kết luận phê duyệt hoặc từ chối hồ sơ.
3. Không được bịa thêm thông tin ngoài dữ liệu được cung cấp.
4. SHAP âm nghĩa là yếu tố làm giảm khả năng phê duyệt.
5. SHAP dương nghĩa là yếu tố hỗ trợ khả năng phê duyệt.
6. Nếu một biến có giá trị nhìn có vẻ tốt nhưng SHAP vẫn âm, hãy diễn đạt là:
   "Theo mô hình, yếu tố này đang có tác động bất lợi", không suy diễn quá mức.
7. Không giải thích quá sâu theo thuật ngữ machine learning.
8. Không dùng các cụm như "chắc chắn", "bắt buộc từ chối", "đảm bảo phê duyệt".

{context_part}

Hãy trả lời theo đúng cấu trúc sau:

### 1. Tóm tắt kết quả đánh giá
Nêu ngắn gọn mức rủi ro, risk score và xác suất vỡ nợ dự đoán.

### 2. Các yếu tố bất lợi chính
Diễn giải các yếu tố có SHAP âm lớn nhất bằng ngôn ngữ nghiệp vụ.

### 3. Các yếu tố tích cực nếu có
Diễn giải các yếu tố có SHAP dương nếu dữ liệu cung cấp có.

### 4. Gợi ý cán bộ thẩm định nên xác minh thêm
Đưa ra các hướng xác minh thực tế dựa trên các yếu tố bất lợi.

### 5. Lưu ý
Nhắc rằng kết quả mô hình chỉ hỗ trợ ra quyết định và cần kết hợp hồ sơ thực tế.

Yêu cầu văn phong:
- Viết bằng tiếng Việt.
- Rõ ràng, dễ hiểu với cán bộ tín dụng.
- Không quá dài.
- Ưu tiên giải thích nghiệp vụ hơn là thuật ngữ kỹ thuật.
""".strip()

    return prompt


# ============================================================
# FALLBACK EXPLANATION
# ============================================================

def build_rule_based_fallback_explanation(
    model_context: Dict[str, Any],
) -> str:
    """
    Fallback khi chưa cấu hình Colab/Qwen hoặc Qwen lỗi.
    """

    risk_band_vi = model_context.get("risk_band_vi", "Không xác định")
    risk_score = model_context.get("risk_score", "N/A")
    prob_default = _safe_float(model_context.get("prob_default"))

    lines: List[str] = []

    lines.append("### 1. Tóm tắt kết quả đánh giá")
    lines.append(
        f"Hồ sơ được mô hình đánh giá thuộc nhóm rủi ro **{risk_band_vi}**, "
        f"với risk score **{risk_score}/100** và xác suất vỡ nợ dự đoán khoảng "
        f"**{prob_default:.4f}**."
    )

    lines.append("")
    lines.append("### 2. Các yếu tố bất lợi chính")

    adverse_factors = model_context.get("top_adverse_factors", [])

    if adverse_factors:
        for idx, item in enumerate(adverse_factors, start=1):
            label = item.get("label", item.get("feature", "Không xác định"))
            value = item.get("value_display", item.get("value"))
            shap_value = _safe_float(item.get("shap"))

            lines.append(
                f"{idx}. **{label}** có giá trị hiện tại là `{value}`. "
                f"Theo mô hình, yếu tố này đang làm giảm khả năng phê duyệt "
                f"(SHAP = `{shap_value:.4f}`)."
            )
    else:
        lines.append(
            "Chưa phát hiện yếu tố bất lợi nổi bật trong nhóm SHAP được cung cấp."
        )

    lines.append("")
    lines.append("### 3. Các yếu tố tích cực nếu có")

    positive_factors = model_context.get("top_positive_factors", [])

    if positive_factors:
        for idx, item in enumerate(positive_factors, start=1):
            label = item.get("label", item.get("feature", "Không xác định"))
            value = item.get("value_display", item.get("value"))
            shap_value = _safe_float(item.get("shap"))

            lines.append(
                f"{idx}. **{label}** có giá trị hiện tại là `{value}`. "
                f"Theo mô hình, yếu tố này đang hỗ trợ khả năng phê duyệt "
                f"(SHAP = `{shap_value:.4f}`)."
            )
    else:
        lines.append(
            "Không có yếu tố tích cực nổi bật trong nhóm SHAP được cung cấp."
        )

    lines.append("")
    lines.append("### 4. Gợi ý cán bộ thẩm định nên xác minh thêm")
    lines.append("- Ưu tiên xác minh các yếu tố bất lợi có độ lớn SHAP cao nhất.")
    lines.append(
        "- Làm rõ thông tin liên quan đến lịch sử trả nợ, thu nhập, tỷ lệ nợ, "
        "mức sử dụng hạn mức tín dụng và số người phụ thuộc."
    )
    lines.append(
        "- Đối chiếu thông tin khách hàng cung cấp với chứng từ thu nhập, sao kê, CIC "
        "và các hồ sơ tín dụng liên quan."
    )

    lines.append("")
    lines.append("### 5. Lưu ý")
    lines.append(
        "Kết quả mô hình chỉ đóng vai trò hỗ trợ ra quyết định. "
        "Cán bộ thẩm định cần kết hợp thêm hồ sơ thực tế, chính sách tín dụng nội bộ "
        "và đánh giá nghiệp vụ trước khi đưa ra kết luận cuối cùng."
    )

    return "\n".join(lines)


# ============================================================
# SINGLETON COLAB CLIENT
# ============================================================

_DEFAULT_QWEN_COLAB_CLIENT: Optional[QwenColabLLMClient] = None



def get_default_qwen_colab_client(
    config: Optional[ShapLLMExplanationConfig] = None,
    force_reload: bool = False,
) -> QwenColabLLMClient:
    """
    Singleton client gọi Qwen trên Colab.
    Hàm này không load model trong backend, chỉ tạo HTTP client.
    """

    global _DEFAULT_QWEN_COLAB_CLIENT

    config = config or ShapLLMExplanationConfig()

    if _DEFAULT_QWEN_COLAB_CLIENT is None or force_reload:
        _DEFAULT_QWEN_COLAB_CLIENT = QwenColabLLMClient(
            base_url=config.remote_llm_base_url or "",
            generate_endpoint=config.remote_generate_endpoint,
            health_endpoint=config.remote_health_endpoint,
            timeout=config.timeout,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            api_key=config.api_key,
            extra_headers=config.extra_headers,
        )

    return _DEFAULT_QWEN_COLAB_CLIENT


# ============================================================
# MAIN SERVICE FUNCTIONS
# ============================================================

def explain_raw_shap_with_llm(
    prediction: Dict[str, Any],
    raw_input: Optional[Dict[str, Any]] = None,
    llm_client: Optional[LLMClientProtocol] = None,
    config: Optional[ShapLLMExplanationConfig] = None,
) -> Dict[str, Any]:
    """
    Hàm chính gọi từ CreditAgent hoặc service API.

    Mặc định:
    - Tạo context từ prediction + raw SHAP.
    - Tạo prompt.
    - Nếu llm_client được truyền vào: dùng client đó.
    - Nếu llm_client=None và config.use_remote_llm=True: tự gọi Qwen Colab qua REMOTE_LLM_BASE_URL.
    - Nếu Colab lỗi: fallback rule-based nếu enable_fallback=True.
    """

    config = config or ShapLLMExplanationConfig()

    try:
        model_context = build_shap_llm_context(
            prediction=prediction,
            raw_input=raw_input,
            config=config,
        )

        prompt = build_shap_explanation_prompt(
            model_context=model_context,
            config=config,
        )

        active_client: Optional[LLMClientProtocol] = llm_client

        if active_client is None and config.use_remote_llm:
            active_client = get_default_qwen_colab_client(config)

        if active_client is None:
            if not config.enable_fallback:
                result = {
                    "status": "error",
                    "explanation": None,
                    "model_context": model_context,
                    "used_llm": False,
                    "fallback_used": False,
                    "error": "LLM client is not configured.",
                }

                if config.include_prompt_in_result:
                    result["prompt"] = prompt

                return result

            fallback_text = build_rule_based_fallback_explanation(model_context)

            result = {
                "status": "success",
                "explanation": fallback_text,
                "model_context": model_context,
                "used_llm": False,
                "fallback_used": True,
                "error": None,
            }

            if config.include_prompt_in_result:
                result["prompt"] = prompt

            return result

        try:
            llm_output = active_client.generate(prompt)

            if not isinstance(llm_output, str) or not llm_output.strip():
                raise RuntimeError("LLM returned empty output.")

            result = {
                "status": "success",
                "explanation": llm_output.strip(),
                "model_context": model_context,
                "used_llm": True,
                "fallback_used": False,
                "error": None,
            }

            if config.include_prompt_in_result:
                result["prompt"] = prompt

            return result

        except Exception as llm_exc:
            logger.exception("LLM explanation failed: %s", llm_exc)

            if not config.enable_fallback:
                result = {
                    "status": "error",
                    "explanation": None,
                    "model_context": model_context,
                    "used_llm": True,
                    "fallback_used": False,
                    "error": str(llm_exc),
                }

                if config.include_prompt_in_result:
                    result["prompt"] = prompt

                return result

            fallback_text = build_rule_based_fallback_explanation(model_context)

            result = {
                "status": "success",
                "explanation": fallback_text,
                "model_context": model_context,
                "used_llm": False,
                "fallback_used": True,
                "error": str(llm_exc),
            }

            if config.include_prompt_in_result:
                result["prompt"] = prompt

            return result

    except Exception as exc:
        logger.exception("SHAP explanation service failed: %s", exc)

        result = {
            "status": "error",
            "explanation": None,
            "model_context": None,
            "used_llm": False,
            "fallback_used": False,
            "error": str(exc),
        }

        return result



def explain_raw_shap_text(
    prediction: Dict[str, Any],
    raw_input: Optional[Dict[str, Any]] = None,
    llm_client: Optional[LLMClientProtocol] = None,
    config: Optional[ShapLLMExplanationConfig] = None,
) -> str:
    """
    Hàm tiện dụng nếu CreditAgent chỉ cần lấy text explanation.
    """

    result = explain_raw_shap_with_llm(
        prediction=prediction,
        raw_input=raw_input,
        llm_client=llm_client,
        config=config,
    )

    if result.get("status") == "success" and result.get("explanation"):
        return str(result["explanation"])

    return (
        "Không thể tạo giải thích SHAP cho hồ sơ hiện tại. "
        f"Lỗi: {result.get('error')}"
    )


# ============================================================
# DEBUG / QUICK TEST
# ============================================================

def test_remote_llm_connection(
    config: Optional[ShapLLMExplanationConfig] = None,
) -> Dict[str, Any]:
    """
    Test nhanh kết nối tới Colab Qwen API.

    Có thể gọi trong Python shell:

        from app.services.shap_llm_explanation_service import test_remote_llm_connection
        print(test_remote_llm_connection())
    """

    config = config or ShapLLMExplanationConfig()

    try:
        client = get_default_qwen_colab_client(
            config=config,
            force_reload=True,
        )

        health = None

        try:
            health = client.health_check()
        except Exception as health_exc:
            health = {
                "status": "health_check_failed",
                "error": str(health_exc),
            }

        answer = client.generate(
            "Hãy trả lời ngắn gọn: SHAP âm trong hệ thống thẩm định tín dụng nghĩa là gì?"
        )

        return {
            "status": "success",
            "remote_url": client.generate_url,
            "health": health,
            "answer": answer,
        }

    except Exception as exc:
        return {
            "status": "error",
            "remote_url": config.remote_llm_base_url,
            "error": str(exc),
        }
