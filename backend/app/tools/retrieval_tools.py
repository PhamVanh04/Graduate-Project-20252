# src/tools/retrieval_tools.py

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.rag.retrieval.retrieval_service import (
    RetrievalService,
    RetrievalServiceConfig,
)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class RetrievalToolsConfig:
    """
    Tool layer cho CrediGuide RAG.

    Bản này KHÔNG định tuyến theo marker/keyword ở tool layer.
    Mọi truy vấn knowledge đều gọi RetrievalService theo luồng mặc định:
        query
        -> search legal top 8
        -> search fee_rate top 8
        -> search product top 8
        -> search all top 8
        -> deduplicate
        -> cross-encoder rerank top 32
        -> chọn top 4
        -> trả context cho LLM

    Tool layer chỉ giữ các entrypoint multi-source.
    """

    chroma_dir: Union[str, Path] = "data/indexes/chroma"
    chroma_collection: str = "banking_documents"
    bm25_index_path: Union[str, Path] = "data/indexes/bm25/bm25_index.pkl"

    embedding_model_name: str = "BAAI/bge-m3"
    device: Optional[str] = None

    # Final chunks đưa vào LLM
    default_top_k: int = 5

    # Multi-source retrieval
    per_source_top_k: int = 12
    rerank_input_limit: int = 48

    dense_top_k: int = 30
    bm25_top_k: int = 30

    use_reranker: bool = True
    cross_encoder_reranker_enabled: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-base"

    max_context_chars_per_chunk: int = 2400
    max_total_context_chars: int = 9000

    # Tool response
    include_results: bool = True
    include_context: bool = True
    max_preview_chars: int = 800


# ============================================================
# HELPERS
# ============================================================

def _trim_text(text: Any, max_chars: int = 800) -> str:
    text = "" if text is None else str(text)

    if len(text) <= max_chars:
        return text

    cut = text[:max_chars]
    last_stop = max(
        cut.rfind("."),
        cut.rfind(";"),
        cut.rfind(":"),
        cut.rfind("?"),
        cut.rfind("!"),
    )

    if last_stop >= int(max_chars * 0.55):
        return cut[: last_stop + 1].rstrip()

    return cut.rstrip() + "..."


def _safe_int(value: Any, default: int) -> int:
    try:
        value = int(value)
        return value if value > 0 else default
    except Exception:
        return default


def _build_service_config(config: RetrievalToolsConfig) -> RetrievalServiceConfig:
    """
    Tạo RetrievalServiceConfig cho luồng multi-source.
    """
    kwargs: Dict[str, Any] = {
        "chroma_dir": config.chroma_dir,
        "chroma_collection": config.chroma_collection,
        "bm25_index_path": config.bm25_index_path,
        "embedding_model_name": config.embedding_model_name,
        "device": config.device,
        "default_top_k": config.default_top_k,
        "per_source_top_k": config.per_source_top_k,
        "rerank_input_limit": config.rerank_input_limit,
        "max_dedup_candidates": config.rerank_input_limit,
        "dense_top_k": config.dense_top_k,
        "bm25_top_k": config.bm25_top_k,
        "cross_encoder_reranker_enabled": config.cross_encoder_reranker_enabled,
        "reranker_model_name": config.reranker_model_name,
        "max_context_chars_per_chunk": config.max_context_chars_per_chunk,
        "max_total_context_chars": config.max_total_context_chars,
        "multi_source_collections": ("legal", "fee_rate", "product", "all"),
    }

    if is_dataclass(RetrievalServiceConfig):
        valid_fields = {f.name for f in fields(RetrievalServiceConfig)}
        kwargs = {k: v for k, v in kwargs.items() if k in valid_fields}

    return RetrievalServiceConfig(**kwargs)


def _get_text(result: Dict[str, Any]) -> str:
    return str(
        result.get("full_text")
        or result.get("text")
        or result.get("content")
        or result.get("text_preview")
        or ""
    )


def _compact_result(
    result: Dict[str, Any],
    max_preview_chars: int = 800,
) -> Dict[str, Any]:
    """
    Rút gọn result nhưng vẫn giữ full_text để RAGAgent có thể kiểm chứng bằng chứng.
    """
    full_text = _get_text(result)
    text = result.get("text") or _trim_text(full_text, max_preview_chars)

    return {
        "source_id": result.get("source_id"),
        "rank": result.get("rank"),
        "collection": result.get("collection"),
        "doc_id": result.get("doc_id"),
        "chunk_id": result.get("chunk_id"),
        "chunk_type": result.get("chunk_type"),
        "parent_heading": result.get("parent_heading"),
        "metadata": result.get("metadata") or {},

        # Scores/debug từ luồng no-marker
        "rrf_score": result.get("rrf_score"),
        "dense_rank": result.get("dense_rank"),
        "bm25_rank": result.get("bm25_rank"),
        "dense_score": result.get("dense_score"),
        "bm25_score": result.get("bm25_score"),
        "cross_encoder_score": result.get("cross_encoder_score"),
        "rerank_score": result.get("rerank_score"),
        "reranker": result.get("reranker"),
        "retriever": result.get("retriever"),
        "retrieval_source": result.get("retrieval_source"),
        "retrieval_sources": result.get("retrieval_sources", []),
        "retrieval_channels": result.get("retrieval_channels", []),
        "requested_banks": result.get("requested_banks", []),
        "candidate_banks": result.get("candidate_banks", []),
        "bank_filter_applied": result.get("bank_filter_applied", False),

        # Text
        "full_text": full_text,
        "text": text,
        "text_preview": _trim_text(full_text, max_preview_chars),
    }


def _build_tool_response(
    tool_name: str,
    query: str,
    retrieval_output: Dict[str, Any],
    include_results: bool = True,
    include_context: bool = True,
    max_preview_chars: int = 800,
) -> Dict[str, Any]:
    results = retrieval_output.get("results") or []

    response: Dict[str, Any] = {
        "tool_name": tool_name,
        "status": "success" if results else "empty",
        "query": query,
        "requested_collection": retrieval_output.get("requested_collection"),
        "resolved_collection": retrieval_output.get("resolved_collection"),
        "num_results": retrieval_output.get("num_results", len(results)),
        "sources": retrieval_output.get("sources", []),
        "retrieval_query": retrieval_output.get("retrieval_query", query),
        "retrieval_strategy": retrieval_output.get("retrieval_strategy"),
        "debug": retrieval_output.get("debug", {}),
    }

    if include_context:
        response["context"] = retrieval_output.get("context", "")

    if include_results:
        response["results"] = [
            _compact_result(r, max_preview_chars=max_preview_chars)
            for r in results
        ]

    return response


def tool_response_to_text(response: Dict[str, Any]) -> str:
    if not response:
        return "Không có kết quả."

    lines: List[str] = []

    lines.append(f"Tool: {response.get('tool_name')}")
    lines.append(f"Status: {response.get('status')}")
    lines.append(f"Query: {response.get('query')}")
    lines.append(f"Resolved collection: {response.get('resolved_collection')}")
    lines.append(f"Num results: {response.get('num_results')}")

    debug = response.get("debug") or {}
    if debug:
        lines.append(f"Reranker: {debug.get('reranker')}")
        lines.append(f"Cross encoder available: {debug.get('cross_encoder_available')}")

    context = response.get("context")
    if context:
        lines.append("\nRetrieved context:")
        lines.append(context)

    sources = response.get("sources") or []
    if sources:
        lines.append("\nSources:")
        for src in sources:
            lines.append(
                f"- {src.get('source_id')}: "
                f"{src.get('collection')} | "
                f"{src.get('doc_id')} | "
                f"{src.get('parent_heading')} | "
                f"rerank={src.get('rerank_score')}"
            )

    return "\n".join(lines)


# ============================================================
# RETRIEVAL TOOLS
# ============================================================

class RetrievalTools:
    """
    Tool wrapper cho RetrievalService.

    Bản no-marker:
    - Tool layer không tự route legal/fee/product.
    - Tất cả knowledge query đều gọi collection="all" để RetrievalService chạy multi-source.
    """

    def __init__(
        self,
        config: Optional[RetrievalToolsConfig] = None,
        retrieval_service: Optional[RetrievalService] = None,
    ):
        self.config = config or RetrievalToolsConfig()

        if retrieval_service is not None:
            self.service = retrieval_service
        else:
            self.service = RetrievalService(_build_service_config(self.config))

    def _call_service(
        self,
        tool_name: str,
        query: str,
        top_k: Optional[int] = None,
        include_results: Optional[bool] = None,
        include_context: Optional[bool] = None,
    ) -> Dict[str, Any]:
        query = str(query or "").strip()

        if not query:
            return {
                "tool_name": tool_name,
                "status": "error",
                "error": "Query is empty.",
                "query": query,
                "num_results": 0,
                "sources": [],
                "results": [],
                "context": "",
            }

        final_top_k = _safe_int(top_k, self.config.default_top_k)
        include_results = self.config.include_results if include_results is None else include_results
        include_context = self.config.include_context if include_context is None else include_context

        # Quan trọng: luôn gọi collection="all".
        # RetrievalService sẽ tự chạy legal + fee_rate + product + all rồi cross-encoder rerank.
        output = self.service.retrieve_for_rag(
            query=query,
            collection="all",
            top_k=final_top_k,
            use_reranker=self.config.use_reranker,
        )

        return _build_tool_response(
            tool_name=tool_name,
            query=query,
            retrieval_output=output,
            include_results=include_results,
            include_context=include_context,
            max_preview_chars=self.config.max_preview_chars,
        )

    # --------------------------------------------------------
    # Public tools
    # --------------------------------------------------------

    def retrieve_context(
        self,
        query: str,
        collection: str = "all",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Tool chính cho RAG answer generation.
        Tham số collection được giữ để tương thích API cũ, nhưng không dùng để filter.
        """
        return self._call_service(
            tool_name="retrieve_context_tool",
            query=query,
            top_k=top_k,
            include_results=True,
            include_context=True,
        )

    def search_banking_knowledge(
        self,
        query: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Tool chính để tra cứu tri thức ngân hàng bằng multi-source retrieval.
        """
        return self._call_service(
            tool_name="search_banking_knowledge_tool",
            query=query,
            top_k=top_k,
        )

    # --------------------------------------------------------
    # LangChain-compatible tools, optional
    # --------------------------------------------------------

    def as_langchain_tools(self) -> List[Any]:
        """
        Tạo LangChain StructuredTool nếu dự án dùng LangChain.
        Bản no-marker chỉ expose 1 tool chính để tránh agent tự route sai.
        """
        try:
            from langchain_core.tools import StructuredTool
            from pydantic import BaseModel, Field
        except ImportError as e:
            raise ImportError(
                "Bạn cần cài langchain-core và pydantic để dùng as_langchain_tools(): "
                "pip install langchain-core pydantic"
            ) from e

        class RetrieveContextArgs(BaseModel):
            query: str = Field(..., description="Câu hỏi/truy vấn cần tra cứu")
            top_k: int = Field(4, description="Số nguồn cuối cùng đưa vào LLM")

        def _as_text(response: Dict[str, Any]) -> str:
            return tool_response_to_text(response)

        return [
            StructuredTool.from_function(
                name="retrieve_context_tool",
                description=(
                    "Tra cứu tri thức ngân hàng bằng multi-source retrieval: "
                    "legal top 8, fee_rate top 8, product top 8, all top 8, "
                    "deduplicate, cross-encoder rerank top 32, trả top 4 context."
                ),
                func=lambda query, top_k=4: _as_text(
                    self.retrieve_context(query=query, top_k=top_k)
                ),
                args_schema=RetrieveContextArgs,
            )
        ]


# ============================================================
# LAZY SINGLETON HELPERS
# ============================================================

_DEFAULT_TOOLS: Optional[RetrievalTools] = None


def get_retrieval_tools(
    config: Optional[RetrievalToolsConfig] = None,
    force_reload: bool = False,
) -> RetrievalTools:
    global _DEFAULT_TOOLS

    if _DEFAULT_TOOLS is None or force_reload:
        _DEFAULT_TOOLS = RetrievalTools(config=config)

    return _DEFAULT_TOOLS


# ============================================================
# FUNCTION-STYLE TOOLS
# ============================================================

def retrieve_context_tool(
    query: str,
    collection: str = "all",
    top_k: int = 4,
) -> Dict[str, Any]:
    return get_retrieval_tools().retrieve_context(
        query=query,
        collection=collection,
        top_k=top_k,
    )


def search_banking_knowledge_tool(
    query: str,
    top_k: int = 4,
) -> Dict[str, Any]:
    return get_retrieval_tools().search_banking_knowledge(
        query=query,
        top_k=top_k,
    )


# ============================================================
# CLI DEBUG
# ============================================================

def _debug_print_response(response: Dict[str, Any]) -> None:
    print("=" * 120)
    print("tool_name:", response.get("tool_name"))
    print("status:", response.get("status"))
    print("query:", response.get("query"))
    print("resolved_collection:", response.get("resolved_collection"))
    print("num_results:", response.get("num_results"))

    debug = response.get("debug") or {}
    if debug:
        print("debug:", debug)

    for r in response.get("results", []):
        print("-" * 120)
        print(
            f"{r.get('source_id')} | "
            f"rank={r.get('rank')} | "
            f"collection={r.get('collection')} | "
            f"type={r.get('chunk_type')} | "
            f"rerank={r.get('rerank_score')} | "
            f"cross={r.get('cross_encoder_score')} | "
            f"sources={r.get('retrieval_sources')}"
        )
        print("doc_id:", r.get("doc_id"))
        print("heading:", r.get("parent_heading"))
        print(r.get("text_preview"))

    print("\nCONTEXT PREVIEW:")
    print(_trim_text(response.get("context", ""), 2000))


if __name__ == "__main__":
    tools = get_retrieval_tools()

    test_queries = [
        "Ban kiểm soát của ngân hàng thương mại phải có tối thiểu bao nhiêu thành viên?",
        "Doanh nghiệp kinh doanh bất động sản được phép thu tiền đặt cọc tối đa bao nhiêu % giá bán nhà ở hình thành trong tương lai?",
        "Công thức tính lãi nợ quá hạn đối với hạn mức thấu chi là gì?",
        "Phí quản lý tài khoản không hoạt động là bao nhiêu?",
        "Điều kiện vay mua nhà là gì?",
    ]

    for query in test_queries:
        res = tools.retrieve_context(query=query, top_k=4)
        _debug_print_response(res)
