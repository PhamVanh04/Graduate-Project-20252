# src/tools/question_tools.py

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


# ============================================================
# CONFIG
# ============================================================

@dataclass
class QuestionToolsConfig:
    """
    Cấu hình tool layer cho question engine.
    """
    question_engine_package: Optional[str] = None
    default_top_k: int = 10
    include_question_blocks: bool = True


# ============================================================
# KEY NORMALIZATION
# ============================================================

KEY_MAP = {
    "NumberOfTime30_59DaysPastDueNotWorse": "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60_89DaysPastDueNotWorse": "NumberOfTime60-89DaysPastDueNotWorse",
}


def normalize_raw_input_keys(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {}

    for k, v in dict(raw_input or {}).items():
        normalized[KEY_MAP.get(k, k)] = v

    return normalized


# ============================================================
# IMPORT question_engine.main_engine
# ============================================================

class QuestionEngineAdapter:
    """
    Adapter load question_engine.main_engine.

    Cần các hàm:
    - generate_questions
    - apply_answers
    - explain_changes
    """

    def __init__(self, config: Optional[QuestionToolsConfig] = None):
        self.config = config or QuestionToolsConfig()
        self.engine = self._load_engine()

    def _load_engine(self):
        project_root = Path.cwd()

        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        candidate_modules = []

        if self.config.question_engine_package:
            candidate_modules.append(self.config.question_engine_package)

        candidate_modules.extend([
            "src.question_engine.main_engine",
            "question_engine.main_engine",
            "main_engine",
        ])

        last_error = None

        for module_name in candidate_modules:
            try:
                module = importlib.import_module(module_name)

                required = [
                    "generate_questions",
                    "apply_answers",
                    "explain_changes",
                ]

                if all(hasattr(module, name) for name in required):
                    return module

            except Exception as e:
                last_error = e
                continue

        raise ImportError(
            "Không import được question_engine.main_engine. "
            "Hãy kiểm tra cấu trúc thư mục hoặc question_engine_package. "
            f"Last error: {repr(last_error)}"
        )

    def generate_questions(
        self,
        raw_input: Dict[str, Any],
        shap_contribs: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        return self.engine.generate_questions(
            raw_input=raw_input,
            shap_contribs=shap_contribs,
            top_k=top_k,
        )

    def apply_answers(
        self,
        raw_input: Dict[str, Any],
        question_blocks: List[Dict[str, Any]],
        answers: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        return self.engine.apply_answers(
            raw_input=raw_input,
            question_blocks=question_blocks,
            answers=answers,
        )

    def explain_changes(
        self,
        audit: List[Dict[str, Any]],
    ) -> List[str]:
        return self.engine.explain_changes(audit)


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


def summarize_question_blocks(
    question_blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Tạo summary ngắn cho question blocks.
    """
    summary = []

    for block in question_blocks or []:
        questions = block.get("questions") or []

        summary.append({
            "feature": block.get("feature"),
            "type": block.get("type"),
            "shap": block.get("shap"),
            "num_questions": len(questions),
        })

    return summary


def compact_question_blocks(
    question_blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Giữ nguyên question blocks nhưng đảm bảo field cơ bản.
    """
    compact = []

    for block in question_blocks or []:
        compact.append({
            "feature": block.get("feature"),
            "type": block.get("type"),
            "shap": block.get("shap"),
            "questions": block.get("questions", []),
        })

    return compact


# ============================================================
# QUESTION TOOLS CLASS
# ============================================================

class QuestionTools:
    """
    Tool wrapper cho dynamic question engine.

    Agent có thể gọi:
    - generate_credit_questions()
    - apply_credit_answers()
    - run_question_flow()
    """

    def __init__(
        self,
        config: Optional[QuestionToolsConfig] = None,
        engine_adapter: Optional[QuestionEngineAdapter] = None,
    ):
        self.config = config or QuestionToolsConfig()
        self.engine = engine_adapter or QuestionEngineAdapter(self.config)

    def generate_credit_questions(
        self,
        raw_input: Dict[str, Any],
        shap_contribs: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Sinh câu hỏi dựa trên các feature có SHAP âm.
        """
        top_k = top_k or self.config.default_top_k
        normalized_input = normalize_raw_input_keys(raw_input)

        try:
            question_blocks = self.engine.generate_questions(
                raw_input=normalized_input,
                shap_contribs=shap_contribs,
                top_k=top_k,
            )

            response = {
                "tool_name": "generate_credit_questions_tool",
                "status": "success",
                "num_question_blocks": len(question_blocks),
                "question_summary": summarize_question_blocks(question_blocks),
            }

            if self.config.include_question_blocks:
                response["question_blocks"] = compact_question_blocks(question_blocks)

            return response

        except Exception as e:
            return {
                "tool_name": "generate_credit_questions_tool",
                "status": "error",
                "error": repr(e),
                "num_question_blocks": 0,
                "question_blocks": [],
            }

    def apply_credit_answers(
        self,
        raw_input: Dict[str, Any],
        question_blocks: List[Dict[str, Any]],
        answers: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Áp dụng câu trả lời vào raw_input.

        Lưu ý:
        - Chỉ các feature adjustable mới được update.
        - Historical feature chỉ dùng để hỏi/giải thích, không update.
        """
        normalized_input = normalize_raw_input_keys(raw_input)

        try:
            updated_raw, audit = self.engine.apply_answers(
                raw_input=normalized_input,
                question_blocks=question_blocks,
                answers=answers,
            )

            updated_raw = normalize_raw_input_keys(updated_raw)
            explanations = self.engine.explain_changes(audit)

            return {
                "tool_name": "apply_credit_answers_tool",
                "status": "success",
                "updated_raw": updated_raw,
                "audit": audit,
                "explanations": explanations,
            }

        except Exception as e:
            return {
                "tool_name": "apply_credit_answers_tool",
                "status": "error",
                "error": repr(e),
                "updated_raw": normalized_input,
                "audit": [],
                "explanations": [],
            }

    def run_question_flow(
        self,
        raw_input: Dict[str, Any],
        shap_contribs: List[Dict[str, Any]],
        answers: Optional[Dict[str, Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Full question flow:
        1. Generate question blocks
        2. Nếu có answers thì apply answers
        3. Trả updated_raw + audit + explanations
        """
        top_k = top_k or self.config.default_top_k
        answers = answers or {}

        gen = self.generate_credit_questions(
            raw_input=raw_input,
            shap_contribs=shap_contribs,
            top_k=top_k,
        )

        if gen.get("status") != "success":
            return {
                "tool_name": "run_question_flow_tool",
                "status": "error",
                "error": gen.get("error"),
                "question_blocks": [],
                "updated_raw": normalize_raw_input_keys(raw_input),
                "audit": [],
                "explanations": [],
            }

        question_blocks = gen.get("question_blocks", [])

        if not answers:
            return {
                "tool_name": "run_question_flow_tool",
                "status": "success",
                "stage": "questions_generated",
                "question_blocks": question_blocks,
                "question_summary": gen.get("question_summary", []),
                "updated_raw": normalize_raw_input_keys(raw_input),
                "audit": [],
                "explanations": [],
            }

        applied = self.apply_credit_answers(
            raw_input=raw_input,
            question_blocks=question_blocks,
            answers=answers,
        )

        return {
            "tool_name": "run_question_flow_tool",
            "status": applied.get("status"),
            "stage": "answers_applied",
            "question_blocks": question_blocks,
            "question_summary": gen.get("question_summary", []),
            "updated_raw": applied.get("updated_raw"),
            "audit": applied.get("audit", []),
            "explanations": applied.get("explanations", []),
        }

    def generate_questions_from_prediction(
        self,
        raw_input: Dict[str, Any],
        prediction: Dict[str, Any],
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Helper: nhận prediction output từ assess_credit_risk_tool,
        lấy shap_contribs để sinh câu hỏi.
        """
        shap_contribs = prediction.get("shap_contribs")

        if shap_contribs is None and "prediction" in prediction:
            shap_contribs = prediction["prediction"].get("shap_contribs")

        if shap_contribs is None:
            return {
                "tool_name": "generate_questions_from_prediction_tool",
                "status": "error",
                "error": "Missing shap_contribs in prediction.",
                "question_blocks": [],
            }

        return self.generate_credit_questions(
            raw_input=raw_input,
            shap_contribs=shap_contribs,
            top_k=top_k,
        )


# ============================================================
# LAZY SINGLETON + FUNCTION STYLE TOOLS
# ============================================================

_DEFAULT_QUESTION_TOOLS: Optional[QuestionTools] = None


def get_question_tools(
    config: Optional[QuestionToolsConfig] = None,
    force_reload: bool = False,
) -> QuestionTools:
    global _DEFAULT_QUESTION_TOOLS

    if _DEFAULT_QUESTION_TOOLS is None or force_reload:
        _DEFAULT_QUESTION_TOOLS = QuestionTools(config=config)

    return _DEFAULT_QUESTION_TOOLS


def generate_credit_questions_tool(
    raw_input: Dict[str, Any],
    shap_contribs: List[Dict[str, Any]],
    top_k: int = 10,
) -> Dict[str, Any]:
    return get_question_tools().generate_credit_questions(
        raw_input=raw_input,
        shap_contribs=shap_contribs,
        top_k=top_k,
    )


def apply_credit_answers_tool(
    raw_input: Dict[str, Any],
    question_blocks: List[Dict[str, Any]],
    answers: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return get_question_tools().apply_credit_answers(
        raw_input=raw_input,
        question_blocks=question_blocks,
        answers=answers,
    )


def run_question_flow_tool(
    raw_input: Dict[str, Any],
    shap_contribs: List[Dict[str, Any]],
    answers: Optional[Dict[str, Dict[str, Any]]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    return get_question_tools().run_question_flow(
        raw_input=raw_input,
        shap_contribs=shap_contribs,
        answers=answers,
        top_k=top_k,
    )


def generate_questions_from_prediction_tool(
    raw_input: Dict[str, Any],
    prediction: Dict[str, Any],
    top_k: int = 10,
) -> Dict[str, Any]:
    return get_question_tools().generate_questions_from_prediction(
        raw_input=raw_input,
        prediction=prediction,
        top_k=top_k,
    )