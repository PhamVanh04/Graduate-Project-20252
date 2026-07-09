# src/agents/service_factory.py

from __future__ import annotations

import os
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple, Type

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    from app.core.app_config import get_app_config
except ImportError:
    from app.core.app_config import get_app_config

from app.rag.llm.remote_client import RemoteQwenClient, RemoteQwenConfig
from app.rag.llm.remote_embedding_client import RemoteEmbeddingModel, RemoteEmbeddingConfig

from app.rag.retrieval.dense_retriever import DenseRetriever
from app.rag.retrieval.bm25_retriever import BM25Retriever
from app.rag.retrieval.retrieval_service import RetrievalService, RetrievalServiceConfig
from app.rag.retrieval.reranker import ResultReranker, RerankerConfig

from app.tools.retrieval_tools import RetrievalTools, RetrievalToolsConfig

from app.agents.rag_agent import RAGAgent, RAGAgentConfig
from app.services.agent_service import AgentService, AgentServiceConfig


# ============================================================
# PROJECT ROOT / ENV
# ============================================================

def _find_project_root() -> Path:
    start = Path(__file__).resolve().parent

    for parent in (start, *start.parents):
        if (parent / ".env").exists():
            return parent

    return Path.cwd()


PROJECT_ROOT = _find_project_root()
ENV_PATH = PROJECT_ROOT / ".env"

if load_dotenv is not None:
    load_dotenv(dotenv_path=ENV_PATH, override=False)


# ============================================================
# SAFE CONFIG BUILDER
# ============================================================

def _filter_kwargs(config_cls: Type[Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if is_dataclass(config_cls):
        allowed = {field.name for field in fields(config_cls)}
        return {key: value for key, value in kwargs.items() if key in allowed}

    return kwargs


def _make_config(config_cls: Type[Any], **kwargs: Any) -> Any:
    return config_cls(**_filter_kwargs(config_cls, kwargs))


# ============================================================
# STRICT ENV HELPERS
# ============================================================

def _env_required_str(name: str) -> str:
    value = os.getenv(name)

    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required env variable: {name}")

    return str(value).strip()


def _env_optional_str(name: str) -> Optional[str]:
    value = os.getenv(name)

    if value is None or str(value).strip() == "":
        return None

    return str(value).strip()


def _env_required_int(name: str) -> int:
    raw = _env_required_str(name)

    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid int env variable {name}={raw!r}") from exc


def _env_required_float(name: str) -> float:
    raw = _env_required_str(name)

    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float env variable {name}={raw!r}") from exc


def _env_required_bool(name: str) -> bool:
    raw = _env_required_str(name)
    normalized = raw.lower()

    if normalized in {"true", "yes", "y", "on"}:
        return True

    if normalized in {"false", "no", "n", "off"}:
        return False

    raise ValueError(
        f"Invalid bool env variable {name}={raw!r}. "
        "Use true/false, yes/no, y/n, on/off."
    )


def _as_tuple(value: Any) -> Tuple[str, ...]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, Iterable):
        parts = [str(part).strip() for part in value if str(part).strip()]
    else:
        parts = []

    if not parts:
        raise ValueError("Tuple env value is empty")

    return tuple(parts)


def _env_required_tuple(name: str) -> Tuple[str, ...]:
    return _as_tuple(_env_required_str(name))


def _resolve_project_path(path_value: str) -> str:
    path = Path(path_value.strip())

    if path.is_absolute():
        return str(path)

    return str((PROJECT_ROOT / path).resolve())


def _env_required_path(name: str) -> str:
    return _resolve_project_path(_env_required_str(name))


# ============================================================
# FACTORY
# ============================================================

def build_remote_agent_service() -> AgentService:
    _ = get_app_config()

    # ========================================================
    # REMOTE CONFIG
    # ========================================================

    use_remote_llm = _env_required_bool("USE_REMOTE_LLM")
    use_remote_embedding = _env_required_bool("USE_REMOTE_EMBEDDING")

    remote_llm_base_url = _env_required_str("REMOTE_LLM_BASE_URL")
    remote_embedding_base_url = _env_required_str("REMOTE_EMBEDDING_BASE_URL")
    remote_rerank_url = (
        _env_optional_str("REMOTE_RERANK_URL")
        or _env_optional_str("RERANK_API_BASE_URL")
        or ""
    )

    # ========================================================
    # INDEX CONFIG
    # ========================================================

    chroma_dir = _env_required_path("CHROMA_DIR")
    chroma_collection = _env_required_str("CHROMA_COLLECTION")
    bm25_index_path = _env_required_path("BM25_INDEX_PATH")

    # ========================================================
    # RETRIEVAL CONFIG
    # ========================================================

    default_top_k = _env_required_int("DEFAULT_TOP_K")
    multi_source_collections = _env_required_tuple("MULTI_SOURCE_COLLECTIONS")
    per_source_top_k = _env_required_int("PER_SOURCE_TOP_K")
    rerank_input_limit = _env_required_int("RERANK_INPUT_LIMIT")
    max_dedup_candidates = _env_required_int("MAX_DEDUP_CANDIDATES")
    dense_top_k = _env_required_int("DENSE_TOP_K")
    bm25_top_k = _env_required_int("BM25_TOP_K")

    # ========================================================
    # FAST PREFILTER CONFIG
    # ========================================================

    fast_prefilter_enabled = _env_required_bool("FAST_PREFILTER_ENABLED")
    fast_prefilter_top_k = _env_required_int("FAST_PREFILTER_TOP_K")
    fast_prefilter_min_per_collection = _env_required_int("FAST_PREFILTER_MIN_PER_COLLECTION")
    prefilter_retrieval_weight = _env_required_float("PREFILTER_RETRIEVAL_WEIGHT")
    prefilter_lexical_weight = _env_required_float("PREFILTER_LEXICAL_WEIGHT")
    reranker_verbose = _env_required_bool("RERANKER_VERBOSE")

    # ========================================================
    # RERANKER CONFIG
    # ========================================================

    cross_encoder_enabled = _env_required_bool("CROSS_ENCODER_RERANKER_ENABLED")
    reranker_model_name = _env_required_str("RERANK_MODEL_NAME")
    reranker_batch_size = _env_required_int("RERANK_BATCH_SIZE")
    reranker_max_chars_per_doc = _env_required_int("RERANK_MAX_CHARS_PER_DOC")
    reranker_timeout = _env_required_int("RERANK_TIMEOUT")
    strict_reranker_load = _env_required_bool("STRICT_RERANKER_LOAD")

    cross_encoder_weight = _env_required_float("CROSS_ENCODER_WEIGHT")
    retrieval_weight = _env_required_float("RETRIEVAL_WEIGHT")
    fallback_retrieval_weight = _env_required_float("FALLBACK_RETRIEVAL_WEIGHT")
    fallback_lexical_weight = _env_required_float("FALLBACK_LEXICAL_WEIGHT")

    # ========================================================
    # LLM CONFIG
    # ========================================================

    llm_max_new_tokens = _env_required_int("LLM_MAX_NEW_TOKENS")
    llm_temperature = _env_required_float("LLM_TEMPERATURE")
    llm_top_p = _env_required_float("LLM_TOP_P")
    llm_timeout = _env_required_int("LLM_TIMEOUT")

    # ========================================================
    # EMBEDDING CONFIG
    # ========================================================

    embedding_timeout = _env_required_int("EMBEDDING_TIMEOUT")
    embedding_batch_size = _env_required_int("EMBEDDING_BATCH_SIZE")
    normalize_embeddings = _env_required_bool("NORMALIZE_EMBEDDINGS")
    embedding_model_name = _env_required_str("EMBEDDING_MODEL_NAME")
    device = _env_optional_str("DEVICE")

    # ========================================================
    # CONTEXT CONFIG
    # ========================================================

    max_context_chars_per_chunk = _env_required_int("MAX_CONTEXT_CHARS_PER_CHUNK")
    max_total_context_chars = _env_required_int("MAX_TOTAL_CONTEXT_CHARS")
    max_preview_chars = _env_required_int("MAX_PREVIEW_CHARS")

    # ========================================================
    # RAG / AGENT CONFIG
    # ========================================================

    rag_include_context = _env_required_bool("RAG_INCLUDE_CONTEXT")
    rag_include_sources = _env_required_bool("RAG_INCLUDE_SOURCES")
    rag_use_llm = _env_required_bool("RAG_USE_LLM")

    agent_use_llm_final_answer = _env_required_bool("AGENT_USE_LLM_FINAL_ANSWER")
    agent_include_debug = _env_required_bool("AGENT_INCLUDE_DEBUG")
    agent_include_payload = _env_required_bool("AGENT_INCLUDE_AGENT_PAYLOAD")

    # ========================================================
    # LLM
    # ========================================================

    qwen = RemoteQwenClient(
        _make_config(
            RemoteQwenConfig,
            base_url=remote_llm_base_url,
            max_new_tokens=llm_max_new_tokens,
            temperature=llm_temperature,
            top_p=llm_top_p,
            timeout=llm_timeout,
        )
    )

    # ========================================================
    # EMBEDDING
    # ========================================================

    remote_embedding = RemoteEmbeddingModel(
        _make_config(
            RemoteEmbeddingConfig,
            base_url=remote_embedding_base_url,
            timeout=embedding_timeout,
            normalize_embeddings=normalize_embeddings,
            batch_size=embedding_batch_size,
        )
    )

    # ========================================================
    # RETRIEVERS
    # ========================================================

    dense = DenseRetriever(
        persist_dir=chroma_dir,
        collection_name=chroma_collection,
        embedding_model=remote_embedding,
    )

    bm25 = BM25Retriever(
        index_path=bm25_index_path,
        auto_load=True,
    )

    # ========================================================
    # RERANKER
    # ========================================================

    reranker = ResultReranker(
        _make_config(
            RerankerConfig,
            cross_encoder_enabled=cross_encoder_enabled,
            model_name=reranker_model_name,
            strict_load=strict_reranker_load,
            cross_encoder_weight=cross_encoder_weight,
            retrieval_weight=retrieval_weight,
            fallback_retrieval_weight=fallback_retrieval_weight,
            fallback_lexical_weight=fallback_lexical_weight,
            max_chars_per_doc=reranker_max_chars_per_doc,
            remote_rerank_url=remote_rerank_url,
            remote_timeout=reranker_timeout,
            remote_batch_size=reranker_batch_size,
            enable_fast_prefilter=fast_prefilter_enabled,
            fast_prefilter_top_k=fast_prefilter_top_k,
            fast_prefilter_min_per_collection=fast_prefilter_min_per_collection,
            prefilter_retrieval_weight=prefilter_retrieval_weight,
            prefilter_lexical_weight=prefilter_lexical_weight,
            verbose=reranker_verbose,
        )
    )

    # ========================================================
    # RETRIEVAL SERVICE
    # ========================================================

    retrieval_service = RetrievalService(
        config=_make_config(
            RetrievalServiceConfig,
            chroma_dir=chroma_dir,
            chroma_collection=chroma_collection,
            bm25_index_path=bm25_index_path,
            embedding_model_name=embedding_model_name,
            device=device,
            default_top_k=default_top_k,
            multi_source_collections=multi_source_collections,
            per_source_top_k=per_source_top_k,
            rerank_input_limit=rerank_input_limit,
            max_dedup_candidates=max_dedup_candidates,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            use_reranker=cross_encoder_enabled,
            cross_encoder_reranker_enabled=cross_encoder_enabled,
            reranker_model_name=reranker_model_name,
            max_context_chars_per_chunk=max_context_chars_per_chunk,
            max_total_context_chars=max_total_context_chars,
        ),
        dense_retriever=dense,
        bm25_retriever=bm25,
        reranker=reranker,
    )

    # ========================================================
    # RETRIEVAL TOOLS
    # ========================================================

    retrieval_tools = RetrievalTools(
        config=_make_config(
            RetrievalToolsConfig,
            chroma_dir=chroma_dir,
            chroma_collection=chroma_collection,
            bm25_index_path=bm25_index_path,
            embedding_model_name=embedding_model_name,
            device=device,
            default_top_k=default_top_k,
            per_source_top_k=per_source_top_k,
            rerank_input_limit=rerank_input_limit,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            use_reranker=cross_encoder_enabled,
            cross_encoder_reranker_enabled=cross_encoder_enabled,
            reranker_model_name=reranker_model_name,
            max_context_chars_per_chunk=max_context_chars_per_chunk,
            max_total_context_chars=max_total_context_chars,
            include_results=True,
            include_context=True,
            max_preview_chars=max_preview_chars,
        ),
        retrieval_service=retrieval_service,
    )

    # ========================================================
    # RAG AGENT
    # ========================================================

    rag_agent = RAGAgent(
        config=_make_config(
            RAGAgentConfig,
            default_top_k=default_top_k,
            include_context=rag_include_context,
            include_sources=rag_include_sources,
            use_llm=rag_use_llm,
        ),
        llm_generate=qwen.generate,
        retrieval_tools=retrieval_tools,
    )

    # ========================================================
    # AGENT SERVICE
    # ========================================================

    service = AgentService(
        config=_make_config(
            AgentServiceConfig,
            use_llm_final_answer=agent_use_llm_final_answer,
            include_debug=agent_include_debug,
            include_agent_payload=agent_include_payload,
            default_top_k=default_top_k,
        ),
        rag_agent=rag_agent,
        llm_generate=qwen.generate,
    )

    return service
