from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from app.agents.service_factory import build_remote_agent_service
from app.schemas.schema import ChatMessage, ChatRequest, ChatResponse


logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================
# SERVICE LOADER
# ============================================================

@lru_cache(maxsize=1)
def get_agent_service():

    return build_remote_agent_service()


# ============================================================
# HELPERS
# ============================================================

def _chat_history_to_dicts(chat_history: List[ChatMessage]) -> List[Dict[str, str]]:
    history: List[Dict[str, str]] = []

    for msg in chat_history or []:
        history.append(
            {
                "role": msg.role,
                "content": msg.content,
            }
        )

    return history


def _normalize_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert internal AgentService response to ChatResponse schema.
    """
    if response is None:
        response = {}

    route_info = response.get("route")
    agent_result = response.get("agent_result") or response.get("agent_payload") or {}

    if isinstance(route_info, dict):
        route_name = (
            route_info.get("intent")
            or route_info.get("tool_name")
            or "agent"
        )
    else:
        route_name = str(route_info or response.get("intent") or "agent")

    sources = (
        response.get("sources")
        or agent_result.get("sources")
        or []
    )

    return {
        "answer": response.get("answer", ""),
        "sources": sources,
        "route": route_name,
        "agent_payload": agent_result,
        "state_updates": response.get("state_updates", {}),
    }


def _call_agent_service(service, req: ChatRequest) -> Dict[str, Any]:
    """
    Support both service.ask(...) and service.chat(...).
    """
    if hasattr(service, "ask"):
        return service.ask(
            user_query=req.question,
            chat_history=_chat_history_to_dicts(req.chat_history),
            top_k=req.top_k,
        )

    raise RuntimeError(
        "Agent service does not expose ask() or chat(). "
        f"Service type: {type(service)}"
    )


# ============================================================
# ROUTES
# ============================================================

@router.get("/health")
def chat_health_check():
    try:
        service = get_agent_service()

        return {
            "status": "ok",
            "module": "chat",
            "service_type": str(type(service)),
        }

    except Exception as e:
        logger.exception("Chat health check failed")

        return {
            "status": "error",
            "module": "chat",
            "error": f"{type(e).__name__}: {e}",
        }


@router.post("/ask", response_model=ChatResponse)
def ask_chatbot(req: ChatRequest):
    """
    Chatbot Agentic RAG.

    Endpoint:
        POST /api/chat/ask
    """
    try:
        service = get_agent_service()

        response = _call_agent_service(
            service=service,
            req=req,
        )

        return _normalize_response(response)

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Chat API failed")
        raise HTTPException(
            status_code=500,
            detail=f"Error while calling chatbot: {type(e).__name__}: {e}",
        )
