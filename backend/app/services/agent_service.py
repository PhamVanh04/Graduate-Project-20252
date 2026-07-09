from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from app.agents.router import (
    AgentRouter,
    RouterConfig,
    RouteDecision,
    RouteIntent,
    route_decision_to_dict,
)
from app.agents.rag_agent import RAGAgent, RAGAgentConfig
from app.agents.prompts import (
    build_final_answer_prompt,
    build_general_chat_message,
    build_unknown_intent_message,
)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class AgentServiceConfig:
    default_top_k: int = 5

    # RAG
    rag_include_context: bool = False
    rag_include_sources: bool = True

    # Final answer
    use_llm_final_answer: bool = False
    include_debug: bool = True
    include_agent_payload: bool = True


# ============================================================
# RESPONSE HELPERS
# ============================================================

def _extract_answer(agent_result: Dict[str, Any]) -> str:
    if not agent_result:
        return ""

    answer = agent_result.get("answer")

    if answer:
        return str(answer)

    if agent_result.get("status") == "error":
        return f"Đã xảy ra lỗi: {agent_result.get('error')}"

    return ""


def _make_success_response(
    query: str,
    route: RouteDecision,
    agent_result: Dict[str, Any],
    answer: str,
    config: AgentServiceConfig,
) -> Dict[str, Any]:
    response = {
        "service": "agent_service",
        "status": "success",
        "query": query,
        "intent": route.intent.value,
        "tool_name": route.tool_name,
        "answer": answer,
        "state_updates": {},
    }

    if config.include_agent_payload:
        response["agent_result"] = agent_result

    if config.include_debug:
        response["route"] = route_decision_to_dict(route)

    return response


def _make_error_response(
    query: str,
    route: Optional[RouteDecision],
    message: str,
    config: AgentServiceConfig,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    response = {
        "service": "agent_service",
        "status": "error",
        "query": query,
        "answer": message,
        "error": error,
    }

    if route is not None and config.include_debug:
        response["route"] = route_decision_to_dict(route)

    return response


# ============================================================
# AGENT SERVICE
# ============================================================

class AgentService:
    """
    Chatbot service for business knowledge only.

    Credit/case assessment is handled by the dedicated Credit Assessment page
    and credit APIs.
    """

    def __init__(
        self,
        config: Optional[AgentServiceConfig] = None,
        router: Optional[AgentRouter] = None,
        rag_agent: Optional[RAGAgent] = None,
        llm_generate: Optional[Callable[[str], str]] = None,
    ):
        self.config = config or AgentServiceConfig()
        self.llm_generate = llm_generate

        self.router = router or AgentRouter(
            RouterConfig(
                default_top_k=self.config.default_top_k,
            )
        )

        self.rag_agent = rag_agent or RAGAgent(
            RAGAgentConfig(
                default_top_k=self.config.default_top_k,
                include_context=self.config.rag_include_context,
                include_sources=self.config.rag_include_sources,
                use_llm=False,
            )
        )

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def ask(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        _ = chat_history
        top_k = top_k or self.config.default_top_k

        route = self.router.route(
            user_query=user_query,
            top_k=top_k,
        )

        if route.intent == RouteIntent.GENERAL_CHAT:
            answer = build_general_chat_message(user_query)

            return _make_success_response(
                query=user_query,
                route=route,
                agent_result={
                    "agent": "general_chat",
                    "status": "success",
                    "answer": answer,
                },
                answer=answer,
                config=self.config,
            )

        if route.intent == RouteIntent.UNKNOWN:
            answer = build_unknown_intent_message(user_query)

            return _make_error_response(
                query=user_query,
                route=route,
                message=answer,
                config=self.config,
            )

        if route.intent == RouteIntent.BANKING_KNOWLEDGE_SEARCH:
            agent_result = self.rag_agent.ask(
                query= user_query,
                top_k = top_k,
            )

            answer = _extract_answer(agent_result)

            if not answer:
                answer = "Đã truy xuất thông tin nhưng chưa tạo được câu trả lời."

            final_answer = self._maybe_generate_final_answer(
                user_query=user_query,
                route=route,
                agent_result=agent_result,
                fallback_answer=answer,
            )

            return _make_success_response(
                query=user_query,
                route=route,
                agent_result=agent_result,
                answer=final_answer,
                config=self.config,
            )

        answer = build_unknown_intent_message(user_query)

        return _make_error_response(
            query=user_query,
            route=route,
            message=answer,
            config=self.config,
        )

    # --------------------------------------------------------
    # Optional final answer LLM
    # --------------------------------------------------------

    def _maybe_generate_final_answer(
        self,
        user_query: str,
        route: RouteDecision,
        agent_result: Dict[str, Any],
        fallback_answer: str,
    ) -> str:
        if not self.config.use_llm_final_answer:
            return fallback_answer

        if self.llm_generate is None:
            return fallback_answer

        try:
            prompt = build_final_answer_prompt(
                user_query=user_query,
                route_decision=route_decision_to_dict(route),
                agent_result=agent_result,
            )

            answer = self.llm_generate(prompt)

            if answer:
                return str(answer).strip()

            return fallback_answer

        except Exception:
            return fallback_answer


# ============================================================
# SINGLETON HELPERS
# ============================================================

_DEFAULT_AGENT_SERVICE: Optional[AgentService] = None


def get_agent_service(
    config: Optional[AgentServiceConfig] = None,
    llm_generate: Optional[Callable[[str], str]] = None,
    force_reload: bool = False,
) -> AgentService:
    global _DEFAULT_AGENT_SERVICE

    if _DEFAULT_AGENT_SERVICE is None or force_reload:
        _DEFAULT_AGENT_SERVICE = AgentService(
            config=config,
            llm_generate=llm_generate,
        )

    return _DEFAULT_AGENT_SERVICE


def agent_service_chat(
    user_query: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    return get_agent_service().chat(
        user_query=user_query,
        top_k=top_k,
    )
