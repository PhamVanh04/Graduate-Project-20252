from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# ROUTE TYPES
# ============================================================

class RouteIntent(str, Enum):
    BANKING_KNOWLEDGE_SEARCH = "banking_knowledge_search"
    GENERAL_CHAT = "general_chat"
    UNKNOWN = "unknown"


@dataclass
class RouteDecision:
    intent: RouteIntent
    tool_name: Optional[str]
    confidence: float
    reason: str
    query: str
    tool_args: Dict[str, Any]
    needs_raw_input: bool = False
    needs_prediction: bool = False
    needs_answers: bool = False


@dataclass
class RouterConfig:
    default_top_k: int = 5
    allow_general_chat: bool = True


# ============================================================
# TEXT UTILS
# ============================================================

def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower().strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text


def contains_any(text: str, terms: List[str]) -> bool:
    return any(term in text for term in terms)


def is_empty_query(query: str) -> bool:
    return not query or not query.strip()


# ============================================================
# GENERAL CHAT
# ============================================================

GENERAL_CHAT_EXACT = {
    "xin chào",
    "chào",
    "chào bạn",
    "xin chao",
    "chao",
    "chao ban",
    "hello",
    "hi",
    "cảm ơn",
    "cam on",
    "thanks",
    "thank you",
    "bạn là ai",
    "ban la ai",
}


NON_GENERAL_MARKERS = [
    "là gì",
    "la gi",
    "thế nào là",
    "the nao la",
    "khái niệm",
    "khai niem",
    "định nghĩa",
    "dinh nghia",
    "giải thích",
    "giai thich",
    "trình bày",
    "trinh bay",
    "nêu hiểu biết",
    "neu hieu biet",
    "cho biết",
    "cho biet",
    "phí",
    "phi",
    "lãi suất",
    "lai suat",
    "luật",
    "luat",
    "quy định",
    "quy dinh",
    "vay",
    "hồ sơ",
    "ho so",
    "điều kiện",
    "dieu kien",
    "rủi ro",
    "rui ro",
    "tín dụng",
    "tin dung",
]


def score_general_chat_intent(query: str) -> Tuple[float, str]:
    q = query.strip().lower()

    if not q:
        return 0.0, ""

    if contains_any(q, NON_GENERAL_MARKERS):
        return 0.0, ""

    if q in GENERAL_CHAT_EXACT:
        return 0.9, "exact general chat query"

    if len(q.split()) <= 3 and any(
        q.startswith(prefix)
        for prefix in ["chào", "chao", "hello", "hi"]
    ):
        return 0.75, "short greeting query"

    return 0.0, ""


# ============================================================
# ROUTER
# ============================================================

class AgentRouter:
    """
    Chatbot has one business flow only.

    General chat is handled directly. Every non-general query goes to
    multi-source banking knowledge retrieval. Credit/case assessment lives in
    the dedicated Credit Assessment page and credit APIs.
    """

    def __init__(self, config: Optional[RouterConfig] = None):
        self.config = config or RouterConfig()

    def route(
        self,
        user_query: str,
        top_k: Optional[int] = None,
    ) -> RouteDecision:
        query = normalize_text(user_query)
        top_k = top_k or self.config.default_top_k

        if is_empty_query(query):
            return RouteDecision(
                intent=RouteIntent.UNKNOWN,
                tool_name=None,
                confidence=0.0,
                reason="empty query",
                query=user_query,
                tool_args={},
            )

        general_score, general_reason = score_general_chat_intent(query)

        if self.config.allow_general_chat and general_score > 0:
            return RouteDecision(
                intent=RouteIntent.GENERAL_CHAT,
                tool_name=None,
                confidence=general_score,
                reason=general_reason,
                query=user_query,
                tool_args={},
            )

        return RouteDecision(
            intent=RouteIntent.BANKING_KNOWLEDGE_SEARCH,
            tool_name="search_banking_knowledge_tool",
            confidence=1.0,
            reason="business_rag_only",
            query=user_query,
            tool_args={
                "query": user_query,
                "top_k": top_k,
            },
        )

    def route_to_dict(
        self,
        user_query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        decision = self.route(
            user_query=user_query,
            top_k=top_k,
        )

        return route_decision_to_dict(decision)


# ============================================================
# SERIALIZATION
# ============================================================

def route_decision_to_dict(decision: RouteDecision) -> Dict[str, Any]:
    return {
        "intent": decision.intent.value,
        "tool_name": decision.tool_name,
        "confidence": decision.confidence,
        "reason": decision.reason,
        "query": decision.query,
        "tool_args": decision.tool_args,
        "needs_raw_input": decision.needs_raw_input,
        "needs_prediction": decision.needs_prediction,
        "needs_answers": decision.needs_answers,
    }


# ============================================================
# LAZY SINGLETON HELPERS
# ============================================================

_DEFAULT_ROUTER: Optional[AgentRouter] = None


def get_router(
    config: Optional[RouterConfig] = None,
    force_reload: bool = False,
) -> AgentRouter:
    global _DEFAULT_ROUTER

    if _DEFAULT_ROUTER is None or force_reload:
        _DEFAULT_ROUTER = AgentRouter(config=config)

    return _DEFAULT_ROUTER


def route_query_tool(
    user_query: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    router = get_router()

    return router.route_to_dict(
        user_query=user_query,
        top_k=top_k,
    )
