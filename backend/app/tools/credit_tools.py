# src/tools/credit_tools.py

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union


# ============================================================
# CONFIG
# ============================================================

@dataclass
class CreditToolsConfig:
    """
    Cấu hình tool layer cho credit model.

    Vì bạn giữ nguyên predictor_service.py, file này sẽ import run_prediction()
    từ predictor_service.py thay vì viết lại risk_service.py.
    """
    credit_model_dir: Union[str, Path] = "src/credit_model"
    predictor_service_module: Optional[str] = None

    include_raw_input: bool = True
    include_shap_contribs: bool = True
    max_shap_items: int = 10


# ============================================================
# KEY NORMALIZATION
# ============================================================

KEY_MAP = {
    "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
}

RAW_COLS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def normalize_raw_input_keys(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chuẩn hóa key input để phù hợp với preprocessor/predictor.
    """
    normalized = {}

    for k, v in dict(raw_input or {}).items():
        normalized[KEY_MAP.get(k, k)] = v

    return normalized


def validate_raw_input(raw_input: Dict[str, Any]) -> List[str]:
    """
    Trả về danh sách cột bị thiếu.
    Không raise để tool có thể trả response rõ ràng cho Agent/UI.
    """
    normalized = normalize_raw_input_keys(raw_input)

    missing = [
        col for col in RAW_COLS
        if col not in normalized
    ]

    return missing


# ============================================================
# IMPORT predictor_service.py
# ============================================================

def load_run_prediction(config: CreditToolsConfig) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """
    Load hàm run_prediction từ predictor_service.py.

    Hỗ trợ nhiều cấu trúc project:
    - src/credit_model/predictor_service.py
    - credit_model/predictor_service.py
    - app/services/predictor_service.py
    - predictor_service.py
    """
    credit_model_dir = Path(config.credit_model_dir)

    if credit_model_dir.exists():
        sys.path.insert(0, str(credit_model_dir.resolve()))

    project_root = Path.cwd()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    candidate_modules = []

    if config.predictor_service_module:
        candidate_modules.append(config.predictor_service_module)

    candidate_modules.extend([
        "src.credit_model.predictor_service",
        "credit_model.predictor_service",
        "app.services.predictor_service",
        "predictor_service",
    ])

    last_error = None

    for module_name in candidate_modules:
        try:
            module = importlib.import_module(module_name)

            if not hasattr(module, "run_prediction"):
                continue

            return getattr(module, "run_prediction")

        except Exception as e:
            last_error = e
            continue

    raise ImportError(
        "Không import được run_prediction từ predictor_service.py. "
        "Hãy kiểm tra credit_model_dir hoặc predictor_service_module. "
        f"Last error: {repr(last_error)}"
    )


# ============================================================
# RESPONSE HELPERS
# ============================================================

def _to_float_safe(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def compact_shap_contribs(
    shap_contribs: List[Dict[str, Any]],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Rút gọn SHAP để Agent/UI dễ đọc.

    Trong predictor.py của bạn:
    shap < 0 nghĩa là feature làm giảm khả năng approval.
    """
    items = []

    for item in shap_contribs or []:
        feature = item.get("feature")
        shap_value = _to_float_safe(item.get("shap"))
        value = item.get("value")

        items.append({
            "feature": feature,
            "shap": shap_value,
            "value": value,
            "effect": "reduce_approval" if shap_value < 0 else "increase_approval",
            "abs_shap": abs(shap_value),
        })

    items = sorted(
        items,
        key=lambda x: x["abs_shap"],
        reverse=True,
    )

    return items[:top_k]


def build_risk_summary(prediction: Dict[str, Any]) -> str:
    """
    Tạo summary ngắn cho Agent hoặc UI.
    """
    prob_default = prediction.get("prob_default")
    risk_score = prediction.get("risk_score")
    risk_band = prediction.get("risk_band")

    return (
        f"Xác suất vỡ nợ dự đoán: {prob_default:.4f}. "
        f"Risk score: {risk_score}/100. "
        f"Nhóm rủi ro: {risk_band}."
    )


def build_credit_tool_response(
    raw_input: Dict[str, Any],
    prediction: Dict[str, Any],
    config: CreditToolsConfig,
) -> Dict[str, Any]:
    shap_contribs = prediction.get("shap_contribs", [])
    compact_shap = compact_shap_contribs(
        shap_contribs,
        top_k=config.max_shap_items,
    )

    response = {
        "tool_name": "assess_credit_risk_tool",
        "status": "success",
        "prob_default": prediction.get("prob_default"),
        "risk_score": prediction.get("risk_score"),
        "risk_band": prediction.get("risk_band"),
        "summary": build_risk_summary(prediction),
        "top_negative_approval": prediction.get("top_negative_approval", []),
        "top_shap_contribs": compact_shap,
    }

    if config.include_shap_contribs:
        response["shap_contribs"] = shap_contribs

    if config.include_raw_input:
        response["raw_input"] = raw_input

    return response


# ============================================================
# CREDIT TOOLS CLASS
# ============================================================

class CreditTools:
    """
    Tool wrapper cho credit model.

    Dùng cho Agent:
    - assess_credit_risk()
    - get_top_risk_factors()
    - validate_credit_input()
    """

    def __init__(
        self,
        config: Optional[CreditToolsConfig] = None,
        run_prediction_func: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        self.config = config or CreditToolsConfig()
        self.run_prediction_func = run_prediction_func or load_run_prediction(self.config)

    def validate_credit_input(
        self,
        raw_input: Dict[str, Any],
    ) -> Dict[str, Any]:
        normalized = normalize_raw_input_keys(raw_input)
        missing = validate_raw_input(normalized)

        return {
            "tool_name": "validate_credit_input_tool",
            "status": "success" if not missing else "missing_fields",
            "missing_fields": missing,
            "normalized_input": normalized,
        }

    def assess_credit_risk(
        self,
        raw_input: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Chạy dự đoán rủi ro tín dụng.
        """
        normalized = normalize_raw_input_keys(raw_input)
        missing = validate_raw_input(normalized)

        if missing:
            return {
                "tool_name": "assess_credit_risk_tool",
                "status": "error",
                "error": "Missing required raw input fields.",
                "missing_fields": missing,
                "raw_input": normalized,
            }

        try:
            prediction = self.run_prediction_func(normalized)

            return build_credit_tool_response(
                raw_input=normalized,
                prediction=prediction,
                config=self.config,
            )

        except Exception as e:
            return {
                "tool_name": "assess_credit_risk_tool",
                "status": "error",
                "error": repr(e),
                "raw_input": normalized,
            }

    def get_top_risk_factors(
        self,
        raw_input: Dict[str, Any],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Trả về các feature ảnh hưởng xấu nhất đến approval.
        """
        result = self.assess_credit_risk(raw_input)

        if result.get("status") != "success":
            return result

        shap_contribs = result.get("shap_contribs", [])

        negative_items = []

        for item in shap_contribs:
            shap_value = _to_float_safe(item.get("shap"))

            if shap_value < 0:
                negative_items.append({
                    "feature": item.get("feature"),
                    "shap": shap_value,
                    "value": item.get("value"),
                    "abs_shap": abs(shap_value),
                    "effect": "reduce_approval",
                })

        negative_items = sorted(
            negative_items,
            key=lambda x: x["abs_shap"],
            reverse=True,
        )[:top_k]

        return {
            "tool_name": "get_top_risk_factors_tool",
            "status": "success",
            "risk_score": result.get("risk_score"),
            "risk_band": result.get("risk_band"),
            "prob_default": result.get("prob_default"),
            "top_negative_factors": negative_items,
        }


# ============================================================
# LAZY SINGLETON + FUNCTION STYLE TOOLS
# ============================================================

_DEFAULT_CREDIT_TOOLS: Optional[CreditTools] = None


def get_credit_tools(
    config: Optional[CreditToolsConfig] = None,
    force_reload: bool = False,
) -> CreditTools:
    global _DEFAULT_CREDIT_TOOLS

    if _DEFAULT_CREDIT_TOOLS is None or force_reload:
        _DEFAULT_CREDIT_TOOLS = CreditTools(config=config)

    return _DEFAULT_CREDIT_TOOLS


def validate_credit_input_tool(
    raw_input: Dict[str, Any],
) -> Dict[str, Any]:
    return get_credit_tools().validate_credit_input(raw_input)


def assess_credit_risk_tool(
    raw_input: Dict[str, Any],
) -> Dict[str, Any]:
    return get_credit_tools().assess_credit_risk(raw_input)


def get_top_risk_factors_tool(
    raw_input: Dict[str, Any],
    top_k: int = 10,
) -> Dict[str, Any]:
    return get_credit_tools().get_top_risk_factors(
        raw_input=raw_input,
        top_k=top_k,
    )