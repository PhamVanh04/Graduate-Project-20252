# src/config/app_config.py

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Nếu chưa cài python-dotenv thì vẫn đọc được biến môi trường hệ thống
    pass


def _get_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class AppConfig:
    # Remote Colab server
    remote_llm_base_url: str = os.getenv("REMOTE_LLM_BASE_URL", "")

    use_remote_llm: bool = _get_bool("USE_REMOTE_LLM", True)
    use_remote_embedding: bool = _get_bool("USE_REMOTE_EMBEDDING", True)

    # Index paths
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/indexes/chroma")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "banking_documents")
    bm25_index_path: str = os.getenv(
        "BM25_INDEX_PATH",
        "data/indexes/bm25/bm25_index.pkl",
    )

    # Retrieval
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "8"))

    # LLM generation
    llm_max_new_tokens: int = int(os.getenv("LLM_MAX_NEW_TOKENS", "512"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))


def get_app_config() -> AppConfig:
    return AppConfig()