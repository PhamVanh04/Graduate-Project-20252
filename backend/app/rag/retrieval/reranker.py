# src/retrieval/reranker.py

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


# ============================================================
# PROJECT ROOT / ENV
# ============================================================

def _find_project_root() -> Path:
    current = Path(__file__).resolve().parent

    for parent in (current, *current.parents):
        if (parent / ".env").exists():
            return parent

    return Path.cwd()


PROJECT_ROOT = _find_project_root()
ENV_PATH = PROJECT_ROOT / ".env"

if load_dotenv is not None:
    load_dotenv(dotenv_path=ENV_PATH, override=False)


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
    raw = _env_required_str(name).lower()

    if raw in {"true", "yes", "y", "on", "1"}:
        return True

    if raw in {"false", "no", "n", "off", "0"}:
        return False

    raise ValueError(
        f"Invalid bool env variable {name}={raw!r}. "
        "Use true/false, yes/no, y/n, on/off, 1/0."
    )


def _env_required_tuple(name: str) -> Tuple[str, ...]:
    raw = _env_required_str(name)

    items = tuple(
        item.strip()
        for item in raw.split(",")
        if item.strip()
    )

    if not items:
        raise ValueError(f"Env variable {name} must contain at least one item.")

    return items


def _value_or_env_str(value: Optional[str], env_name: str) -> str:
    if value is not None and str(value).strip() != "":
        return str(value).strip()

    return _env_required_str(env_name)


def _value_or_env_int(value: Optional[int], env_name: str) -> int:
    if value is not None:
        return int(value)

    return _env_required_int(env_name)


def _value_or_env_float(value: Optional[float], env_name: str) -> float:
    if value is not None:
        return float(value)

    return _env_required_float(env_name)


def _value_or_env_bool(value: Optional[bool], env_name: str) -> bool:
    if value is not None:
        return bool(value)

    return _env_required_bool(env_name)


def _value_or_env_tuple(
    value: Optional[Iterable[str]],
    env_name: str,
) -> Tuple[str, ...]:
    if value is not None:
        items = tuple(
            str(item).strip()
            for item in value
            if str(item).strip()
        )

        if items:
            return items

    return _env_required_tuple(env_name)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class RerankerConfig:
    """
    Cross-encoder reranker cho pipeline multi-source retrieval.

    Bản strict config:
    - Không đặt default vận hành trong code.
    - Nếu service_factory không truyền tham số, tự đọc bắt buộc từ .env.
    - Không dùng debug hardcode theo một case cụ thể.
    - Không gọi cross-encoder 2 lần.
    - Cross-encoder chỉ chạy qua remote reranker Colab.
    """

    cross_encoder_enabled: Optional[bool] = None
    model_name: Optional[str] = None
    max_chars_per_doc: Optional[int] = None

    remote_rerank_url: Optional[str] = None
    remote_endpoint: Optional[str] = None
    remote_timeout: Optional[int] = None
    remote_batch_size: Optional[int] = None

    enable_fast_prefilter: Optional[bool] = None
    fast_prefilter_top_k: Optional[int] = None
    fast_prefilter_min_per_collection: Optional[int] = None
    prefilter_retrieval_weight: Optional[float] = None
    prefilter_lexical_weight: Optional[float] = None
    verbose: Optional[bool] = None

    cross_encoder_weight: Optional[float] = None
    retrieval_weight: Optional[float] = None
    fallback_retrieval_weight: Optional[float] = None
    fallback_lexical_weight: Optional[float] = None
    strict_load: Optional[bool] = None

    token_min_length: Optional[int] = None
    score_keys: Optional[Tuple[str, ...]] = None

    output_retriever_name: Optional[str] = None
    method_cross_encoder: Optional[str] = None
    method_fallback: Optional[str] = None

    def __post_init__(self) -> None:
        self.cross_encoder_enabled = _value_or_env_bool(
            self.cross_encoder_enabled,
            "CROSS_ENCODER_RERANKER_ENABLED",
        )

        self.model_name = _value_or_env_str(
            self.model_name,
            "RERANK_MODEL_NAME",
        )

        self.max_chars_per_doc = _value_or_env_int(
            self.max_chars_per_doc,
            "RERANK_MAX_CHARS_PER_DOC",
        )

        self.remote_endpoint = _value_or_env_str(
            self.remote_endpoint,
            "RERANK_REMOTE_ENDPOINT",
        )

        self.remote_timeout = _value_or_env_int(
            self.remote_timeout,
            "RERANK_TIMEOUT",
        )

        self.remote_batch_size = _value_or_env_int(
            self.remote_batch_size,
            "RERANK_BATCH_SIZE",
        )

        self.enable_fast_prefilter = _value_or_env_bool(
            self.enable_fast_prefilter,
            "FAST_PREFILTER_ENABLED",
        )

        self.fast_prefilter_top_k = _value_or_env_int(
            self.fast_prefilter_top_k,
            "FAST_PREFILTER_TOP_K",
        )

        self.fast_prefilter_min_per_collection = _value_or_env_int(
            self.fast_prefilter_min_per_collection,
            "FAST_PREFILTER_MIN_PER_COLLECTION",
        )

        self.prefilter_retrieval_weight = _value_or_env_float(
            self.prefilter_retrieval_weight,
            "PREFILTER_RETRIEVAL_WEIGHT",
        )

        self.prefilter_lexical_weight = _value_or_env_float(
            self.prefilter_lexical_weight,
            "PREFILTER_LEXICAL_WEIGHT",
        )

        self.verbose = _value_or_env_bool(
            self.verbose,
            "RERANKER_VERBOSE",
        )

        self.cross_encoder_weight = _value_or_env_float(
            self.cross_encoder_weight,
            "CROSS_ENCODER_WEIGHT",
        )

        self.retrieval_weight = _value_or_env_float(
            self.retrieval_weight,
            "RETRIEVAL_WEIGHT",
        )

        self.fallback_retrieval_weight = _value_or_env_float(
            self.fallback_retrieval_weight,
            "FALLBACK_RETRIEVAL_WEIGHT",
        )

        self.fallback_lexical_weight = _value_or_env_float(
            self.fallback_lexical_weight,
            "FALLBACK_LEXICAL_WEIGHT",
        )

        self.strict_load = _value_or_env_bool(
            self.strict_load,
            "STRICT_RERANKER_LOAD",
        )

        self.token_min_length = _value_or_env_int(
            self.token_min_length,
            "RERANK_TOKEN_MIN_LENGTH",
        )

        self.score_keys = _value_or_env_tuple(
            self.score_keys,
            "RERANK_SCORE_KEYS",
        )

        self.output_retriever_name = _value_or_env_str(
            self.output_retriever_name,
            "RERANK_OUTPUT_RETRIEVER_NAME",
        )

        self.method_cross_encoder = _value_or_env_str(
            self.method_cross_encoder,
            "RERANK_METHOD_CROSS_ENCODER",
        )

        self.method_fallback = _value_or_env_str(
            self.method_fallback,
            "RERANK_METHOD_FALLBACK",
        )

        remote_from_config = (
            self.remote_rerank_url
            or _env_optional_str("REMOTE_RERANK_URL")
            or _env_optional_str("RERANK_API_BASE_URL")
        )

        if self.cross_encoder_enabled and not remote_from_config:
            raise ValueError(
                "CROSS_ENCODER_RERANKER_ENABLED=true nhưng thiếu REMOTE_RERANK_URL."
            )

        self.remote_rerank_url = remote_from_config if self.cross_encoder_enabled else None


# ============================================================
# BASIC UTILS
# ============================================================

def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def compact_spaces(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def tokenize(text: Any, token_min_length: int) -> List[str]:
    text = normalize_text(text)

    tokens = re.findall(
        r"[a-zA-ZÀ-Ỵà-ỹ0-9]+(?:[-_/][a-zA-ZÀ-Ỵà-ỹ0-9]+)*",
        text,
        flags=re.UNICODE,
    )

    return [
        token
        for token in tokens
        if len(token) >= token_min_length
    ]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default

        return float(value)
    except Exception:
        return default


def minmax_normalize(values: List[float]) -> List[float]:
    if not values:
        return []

    min_value = min(values)
    max_value = max(values)

    if math.isclose(min_value, max_value):
        return [1.0 for _ in values]

    return [
        (value - min_value) / (max_value - min_value)
        for value in values
    ]


def get_metadata(result: Dict[str, Any]) -> Dict[str, Any]:
    metadata = result.get("metadata")

    if isinstance(metadata, dict):
        return dict(metadata)

    return {}


def get_field(
    result: Dict[str, Any],
    field: str,
    default: str = "",
) -> str:
    metadata = get_metadata(result)

    value = result.get(field)

    if value is None or value == "":
        value = metadata.get(field, default)

    return str(value or default)


def get_text(result: Dict[str, Any]) -> str:
    return str(
        result.get("full_text")
        or result.get("text")
        or result.get("content")
        or result.get("document")
        or result.get("text_preview")
        or ""
    )


def build_document_for_rerank(
    result: Dict[str, Any],
    max_chars: int,
) -> str:
    collection = get_field(result, "collection")
    doc_id = get_field(result, "doc_id")
    chunk_type = get_field(result, "chunk_type")
    heading = get_field(result, "parent_heading")
    text = get_text(result)

    document = (
        f"collection: {collection}\n"
        f"doc_id: {doc_id}\n"
        f"chunk_type: {chunk_type}\n"
        f"heading: {heading}\n"
        f"content:\n{text}"
    )

    document = compact_spaces(document)

    if len(document) > max_chars:
        return document[:max_chars].rstrip() + "..."

    return document


def lexical_overlap_score(
    query: str,
    document: str,
    token_min_length: int,
) -> float:
    query_tokens = set(tokenize(query, token_min_length=token_min_length))
    document_tokens = set(tokenize(document, token_min_length=token_min_length))

    if not query_tokens or not document_tokens:
        return 0.0

    overlap = query_tokens.intersection(document_tokens)

    return len(overlap) / max(len(query_tokens), 1)


def select_fast_prefilter_indices(
    candidates: List[Dict[str, Any]],
    prefilter_scores: List[float],
    retrieval_scores: List[float],
    top_k: int,
    min_per_collection: int,
) -> List[int]:
    if not candidates:
        return []

    if top_k >= len(candidates):
        return list(range(len(candidates)))

    sorted_indices = sorted(
        range(len(candidates)),
        key=lambda index: (
            safe_float(prefilter_scores[index]),
            safe_float(retrieval_scores[index]),
        ),
        reverse=True,
    )

    selected: List[int] = []
    used = set()

    if min_per_collection > 0:
        grouped: Dict[str, List[int]] = {}

        for index in sorted_indices:
            collection = get_field(
                candidates[index],
                "collection",
                default="unknown",
            )
            grouped.setdefault(collection, []).append(index)

        for indices in grouped.values():
            for index in indices[:min_per_collection]:
                if len(selected) >= top_k:
                    break

                if index not in used:
                    selected.append(index)
                    used.add(index)

            if len(selected) >= top_k:
                break

    for index in sorted_indices:
        if len(selected) >= top_k:
            break

        if index not in used:
            selected.append(index)
            used.add(index)

    selected.sort(
        key=lambda index: (
            safe_float(prefilter_scores[index]),
            safe_float(retrieval_scores[index]),
        ),
        reverse=True,
    )

    return selected


# ============================================================
# CROSS ENCODER WRAPPER
# ============================================================

class OptionalCrossEncoder:
    """
    Wrapper gọi remote reranker Colab.
    """

    def __init__(self, config: RerankerConfig):
        self.config = config
        self.available = False
        self.mode = "disabled"
        self.model_name = str(config.model_name)
        self.remote_url: Optional[str] = None
        self.last_predict_success = False
        self.last_latency_seconds: Optional[float] = None
        self.last_error: Optional[str] = None

        if not config.cross_encoder_enabled:
            return

        self.remote_url = config.remote_rerank_url

        if not self.remote_url:
            self.mode = "fallback"
            self.last_error = "remote_url is empty"

            if self.config.strict_load:
                raise RuntimeError(
                    "CROSS_ENCODER_RERANKER_ENABLED=true nhưng thiếu remote reranker URL."
                )

            print("[OptionalCrossEncoder] Remote reranker URL is empty; fallback scoring will be used.")
            return

        self.remote_url = self.remote_url.rstrip("/")
        self.available = True
        self.mode = "remote"
        self.model_name = f"remote:{config.model_name}"
        print(f"[OptionalCrossEncoder] Using remote reranker: {self.remote_url}")

    def _predict_remote(
        self,
        query: str,
        documents: List[str],
    ) -> List[float]:
        import requests

        if not self.remote_url:
            raise RuntimeError("remote_url is empty")

        endpoint = str(self.config.remote_endpoint)

        url = f"{self.remote_url}{endpoint}"

        payload = {
            "query": query,
            "documents": documents,
            "batch_size": self.config.remote_batch_size,
            "max_chars_per_doc": self.config.max_chars_per_doc,
        }

        start_time = time.perf_counter()

        response = requests.post(
            url,
            json=payload,
            timeout=self.config.remote_timeout,
        )
        response.raise_for_status()

        data = response.json()

        self.last_latency_seconds = float(
            data.get("latency_seconds")
            or (time.perf_counter() - start_time)
        )

        scores = data.get("scores")

        if scores is None:
            raise RuntimeError(f"Remote rerank response missing scores: {data}")

        if len(scores) != len(documents):
            raise RuntimeError(
                f"Remote rerank returned {len(scores)} scores "
                f"for {len(documents)} documents"
            )

        return [
            float(score)
            for score in scores
        ]

    def predict(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> List[float]:
        self.last_predict_success = False
        self.last_error = None
        self.last_latency_seconds = None

        if not self.available or not results:
            return [0.0 for _ in results]

        documents = [
            build_document_for_rerank(
                result=result,
                max_chars=int(self.config.max_chars_per_doc),
            )
            for result in results
        ]

        try:
            scores = self._predict_remote(
                query=query,
                documents=documents,
            )

            self.last_predict_success = True
            return scores

        except Exception as error:
            self.last_error = repr(error)

            if self.config.strict_load:
                raise error

            print(
                "[OptionalCrossEncoder] Remote rerank lỗi, fallback sang retrieval score + lexical overlap. "
                f"lỗi={repr(error)}"
            )

            return [0.0 for _ in results]


# ============================================================
# MAIN RERANKER
# ============================================================

class ResultReranker:
    """
    Reranker không dùng marker nghiệp vụ.

    Luồng:
    1. Nhận candidate pool từ retrieval.
    2. Tính retrieval score + lexical overlap.
    3. Fast prefilter nếu bật.
    4. Cross-encoder rerank trên nhóm đã lọc.
    5. Fallback sang retrieval + lexical nếu cross-encoder lỗi.
    """

    def __init__(self, config: Optional[RerankerConfig] = None):
        self.config = config or RerankerConfig()
        self.cross_encoder = OptionalCrossEncoder(self.config)

    def _base_retrieval_score(
        self,
        result: Dict[str, Any],
        fallback_rank: int,
    ) -> float:
        for key in self.config.score_keys:
            value = result.get(key)

            if value is not None:
                return safe_float(value)

        rank = safe_float(result.get("rank"), float(fallback_rank))
        return 1.0 / max(rank, 1.0)

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        collection: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not results:
            return []

        candidates = [
            dict(result)
            for result in results
        ]

        retrieval_raw_scores = [
            self._base_retrieval_score(result, fallback_rank=index)
            for index, result in enumerate(candidates, start=1)
        ]
        retrieval_scores = minmax_normalize(retrieval_raw_scores)

        documents = [
            build_document_for_rerank(
                result=result,
                max_chars=int(self.config.max_chars_per_doc),
            )
            for result in candidates
        ]

        lexical_raw_scores = [
            lexical_overlap_score(
                query=query,
                document=document,
                token_min_length=int(self.config.token_min_length),
            )
            for document in documents
        ]
        lexical_scores = minmax_normalize(lexical_raw_scores)

        prefilter_scores = [
            (
                float(self.config.prefilter_retrieval_weight) * retrieval_scores[index]
                + float(self.config.prefilter_lexical_weight) * lexical_scores[index]
            )
            for index in range(len(candidates))
        ]

        for index, item in enumerate(candidates):
            item["candidate_pool_size"] = len(candidates)
            item["retrieval_score_raw"] = retrieval_raw_scores[index]
            item["retrieval_score_norm"] = retrieval_scores[index]
            item["lexical_overlap_score"] = lexical_scores[index]
            item["prefilter_score"] = float(prefilter_scores[index])

        if self.cross_encoder.available and self.config.enable_fast_prefilter:
            requested_prefilter_k = int(self.config.fast_prefilter_top_k)

            selected_indices = select_fast_prefilter_indices(
                candidates=candidates,
                prefilter_scores=prefilter_scores,
                retrieval_scores=retrieval_scores,
                top_k= requested_prefilter_k,
                min_per_collection=int(self.config.fast_prefilter_min_per_collection),
            )
        else:
            selected_indices = list(range(len(candidates)))

        selected_index_set = set(selected_indices)

        selected_candidates = [
            candidates[index]
            for index in selected_indices
        ]

        for rank_after_prefilter, original_index in enumerate(selected_indices, start=1):
            candidates[original_index]["prefilter_selected"] = True
            candidates[original_index]["rank_after_prefilter"] = rank_after_prefilter
            candidates[original_index]["cross_encoder_input_size"] = len(selected_candidates)

        for index, item in enumerate(candidates):
            if index not in selected_index_set:
                item["prefilter_selected"] = False
                item["cross_encoder_input_size"] = len(selected_candidates)

        if self.config.verbose:
            print(
                "[ResultReranker] "
                f"candidate_pool={len(candidates)}, "
                f"cross_encoder_input={len(selected_candidates)}, "
                f"fast_prefilter_enabled={self.config.enable_fast_prefilter}, "
                f"max_chars_per_doc={self.config.max_chars_per_doc}"
            )

        cross_raw_scores = [
            0.0
            for _ in candidates
        ]

        cross_scores = [
            0.0
            for _ in candidates
        ]

        cross_encoder_success = False

        if self.cross_encoder.available and selected_candidates:
            selected_cross_raw_scores = self.cross_encoder.predict(
                query=query,
                results=selected_candidates,
            )

            cross_encoder_success = (
                self.cross_encoder.available
                and self.cross_encoder.last_predict_success
            )

            if cross_encoder_success:
                selected_cross_scores = minmax_normalize(selected_cross_raw_scores)

                for local_position, original_index in enumerate(selected_indices):
                    cross_raw_scores[original_index] = float(
                        selected_cross_raw_scores[local_position]
                    )
                    cross_scores[original_index] = float(
                        selected_cross_scores[local_position]
                    )

        if cross_encoder_success:
            ranking_indices = selected_indices
        else:
            ranking_indices = list(range(len(candidates)))

        ranked_candidates: List[Dict[str, Any]] = []

        for index in ranking_indices:
            item = candidates[index]

            item["rank_before_rerank"] = item.get("rank", index + 1)
            item["cross_encoder_raw_score"] = cross_raw_scores[index]
            item["cross_encoder_score"] = cross_scores[index]
            item["cross_encoder_available"] = cross_encoder_success
            item["reranker_model_name"] = self.cross_encoder.model_name
            item["reranker_mode"] = self.cross_encoder.mode
            item["remote_rerank_latency_seconds"] = self.cross_encoder.last_latency_seconds
            item["reranker_error"] = self.cross_encoder.last_error

            if cross_encoder_success:
                rerank_score = (
                    float(self.config.cross_encoder_weight) * cross_scores[index]
                    + float(self.config.retrieval_weight) * retrieval_scores[index]
                )
                item["reranker"] = self.config.method_cross_encoder
            else:
                rerank_score = (
                    float(self.config.fallback_retrieval_weight) * retrieval_scores[index]
                    + float(self.config.fallback_lexical_weight) * lexical_scores[index]
                )
                item["reranker"] = self.config.method_fallback

            item["rerank_score"] = float(rerank_score)
            item["retriever"] = self.config.output_retriever_name

            if collection:
                item["rerank_collection"] = collection

            ranked_candidates.append(item)

        ranked_candidates.sort(
            key=lambda item: (
                safe_float(item.get("rerank_score")),
                safe_float(item.get("cross_encoder_score")),
                safe_float(item.get("retrieval_score_norm")),
            ),
            reverse=True,
        )

        if top_k is not None:
            ranked_candidates = ranked_candidates[: int(top_k)]

        for rank, item in enumerate(ranked_candidates, start=1):
            item["rank"] = rank

        return ranked_candidates
