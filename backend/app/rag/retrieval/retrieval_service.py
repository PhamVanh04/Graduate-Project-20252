# src/retrieval/retrieval_service.py

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from app.rag.retrieval.bm25_retriever import BM25Retriever
from app.rag.retrieval.dense_retriever import DenseRetriever


@dataclass
class RetrievalServiceConfig:
    """
    RetrievalService không dùng marker để định tuyến.

    Luồng multi-source:
        query
        -> search từng collection top N
        -> deduplicate
        -> đưa candidate pool vào external ResultReranker nếu có
        -> ResultReranker tự fast prefilter rồi remote cross-encoder rerank
        -> chọn final top_k
        -> format context cho LLM
    """

    chroma_dir: Union[str, Path] = "data/indexes/chroma"
    chroma_collection: str = "banking_documents"
    bm25_index_path: Union[str, Path] = "data/indexes/bm25/bm25_index.pkl"

    embedding_model_name: str = "BAAI/bge-m3"
    device: Optional[str] = None

    default_top_k: int = 5

    multi_source_collections: Tuple[str, ...] = (
        "legal",
        "fee_rate",
        "product",
        "banking_knowledge",
        "all",
    )
    per_source_top_k: int = 12

    dense_top_k: int = 12
    bm25_top_k: int = 12

    rerank_input_limit: int = 60
    max_dedup_candidates: int = 60

    cross_encoder_reranker_enabled: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-base"

    max_context_chars_per_chunk: int = 900
    max_total_context_chars: int = 3200

    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0


VIETNAMESE_STOPWORDS = {
    "và", "của", "cho", "là", "có", "các", "một", "những", "được",
    "trong", "với", "theo", "tại", "từ", "đến", "về", "này", "đó",
    "khi", "nếu", "thì", "hoặc", "không", "phải", "để", "bằng",
    "trên", "dưới", "ra", "vào", "sau", "trước", "như", "nào",
    "gì", "bao", "nhiêu", "hãy", "nêu", "trình", "bày", "vì",
    "người", "khách", "hàng", "doanh", "nghiệp",
}


BANK_ALIASES: Dict[str, Tuple[str, ...]] = {
    "pgbank": ("pgbank", "pg bank"),
    "bidv": ("bidv",),
    "vietcombank": ("vietcombank", "vcb"),
    "baoviet": ("baoviet", "bao viet", "baoviet bank", "bao viet bank"),
    "lotte": ("lotte", "lotte finance"),
}


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_for_search(text: Any) -> str:
    value = normalize_text(text).lower()
    typo_map = {
        "chiếu khấu": "chiết khấu",
        "chiet khau": "chiết khấu",
        "nếu khái niệm": "nêu khái niệm",
        "hãy nếu khái niệm": "hãy nêu khái niệm",
    }
    for wrong, correct in typo_map.items():
        value = value.replace(wrong, correct)
    return re.sub(r"\s+", " ", value).strip()


def contains_alias(text: str, alias: str) -> bool:
    alias = normalize_for_search(alias)
    if not alias:
        return False

    pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def detect_banks_in_text(text: Any) -> List[str]:
    text_norm = normalize_for_search(text)
    if not text_norm:
        return []

    matches: List[str] = []
    for bank, aliases in BANK_ALIASES.items():
        if any(contains_alias(text_norm, alias) for alias in aliases):
            matches.append(bank)
    return matches


def detect_requested_banks(query: str) -> List[str]:
    return detect_banks_in_text(query)


def tokenize(text: Any) -> List[str]:
    text_norm = normalize_for_search(text)
    tokens = re.findall(
        r"[a-zA-ZÀ-Ỵà-ỹ0-9]+(?:[-_/][a-zA-ZÀ-Ỵà-ỹ0-9]+)*",
        text_norm,
        flags=re.UNICODE,
    )
    return [token for token in tokens if len(token) > 1 and token not in VIETNAMESE_STOPWORDS]


def trim_text(text: Any, max_chars: int) -> str:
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


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def get_result_metadata(item: Dict[str, Any]) -> Dict[str, Any]:
    return dict(item.get("metadata") or {})


def get_result_field(item: Dict[str, Any], field: str, default: str = "") -> str:
    metadata = get_result_metadata(item)
    value = item.get(field)
    if value is None or value == "":
        value = metadata.get(field, default)
    return str(value or default)


def get_result_text(item: Dict[str, Any]) -> str:
    return str(
        item.get("full_text")
        or item.get("text")
        or item.get("content")
        or item.get("text_preview")
        or item.get("document")
        or ""
    )
def get_candidate_origin_text(item: Dict[str, Any]) -> str:
    return str(item.get("chunk_id") or "")

def filter_candidates_by_requested_bank(
    candidates: List[Dict[str, Any]],
    query: str,
) -> List[Dict[str, Any]]:
    requested_banks = set(detect_requested_banks(query))
    if not requested_banks:
        return candidates

    filtered: List[Dict[str, Any]] = []
    for item in candidates:
        candidate_banks = set(detect_banks_in_text(get_candidate_origin_text(item)))

        # Keep neutral legal/knowledge chunks that do not identify a specific bank,
        # but remove chunks whose origin clearly belongs to a different bank.
        if candidate_banks and not candidate_banks.intersection(requested_banks):
            continue

        copied = dict(item)
        copied["requested_banks"] = sorted(requested_banks)
        copied["candidate_banks"] = sorted(candidate_banks)
        copied["bank_filter_applied"] = True
        filtered.append(copied)

    return filtered


def get_candidate_key(item: Dict[str, Any]) -> str:
    chunk_id = item.get("id")
    if chunk_id:
        return str(chunk_id)

def base_candidate_score(item: Dict[str, Any], fallback_rank: int = 9999) -> float:
    key ="rrf_score"
    return safe_float(item.get(key))


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    fused: Dict[str, Dict[str, Any]] = {}

    def add_result(result: Dict[str, Any], source: str, weight: float) -> None:
        key = get_candidate_key(result)
        if not key:
            return

        rank = int(result.get("rank", 9999))
        contribution = weight / (rrf_k + rank)

        if key not in fused:
            copied = dict(result)
            copied["id"] =result.get("id")
            copied["rrf_score"] = 0.0
            copied["dense_rank"] = None
            copied["bm25_rank"] = None
            copied["dense_score"] = None
            copied["bm25_score"] = None
            copied["retrieval_channels"] = []
            fused[key] = copied

        item = fused[key]
        item["rrf_score"] += contribution

        if source == "dense":
            item["dense_rank"] = rank
            item["dense_score"] = result.get("score") or result.get("distance")
        elif source == "bm25":
            item["bm25_rank"] = rank
            item["bm25_score"] = result.get("score")

        if source not in item["retrieval_channels"]:
            item["retrieval_channels"].append(source)

        for field in [
            "text",
            "full_text",
            "content",
            "metadata",
            "doc_id",
            "collection",
            "chunk_type",
            "parent_heading",
        ]:
            if not item.get(field) and result.get(field):
                item[field] = result[field]

    for item in dense_results or []:
        add_result(item, source="dense", weight=dense_weight)
    for item in bm25_results or []:
        add_result(item, source="bm25", weight=bm25_weight)

    output = list(fused.values())
    output.sort(key=lambda x: safe_float(x.get("rrf_score")), reverse=True)
    if top_k is not None:
        output = output[:top_k]

    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
        item["rank_before_cross_encoder"] = rank
        item["retriever"] = "rrf"
    return output


def deduplicate_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}

    for idx, item in enumerate(candidates or [], start=1):
        key = get_candidate_key(item)
        retrieval_source = item.get("retrieval_source", "unknown")

        if key not in merged:
            copied = dict(item)
            copied["retrieval_sources"] = [retrieval_source]
            merged[key] = copied
            continue

        old = merged[key]
        if retrieval_source not in old.get("retrieval_sources", []):
            old.setdefault("retrieval_sources", []).append(retrieval_source)
    output = list(merged.values())
    return output


def normalize_result_item(item: Dict[str, Any], source_index: int, max_text_chars: int) -> Dict[str, Any]:
    metadata = get_result_metadata(item)

    chunk_id = item.get("chunk_id") or item.get("id") or metadata.get("chunk_id", "")
    doc_id = item.get("doc_id") or metadata.get("doc_id") or metadata.get("source_doc_id", "")
    collection = item.get("collection") or metadata.get("collection", "")
    chunk_type = item.get("chunk_type") or metadata.get("chunk_type", "")
    parent_heading = item.get("parent_heading") or metadata.get("parent_heading", "")

    text = get_result_text(item)

    return {
        "source_id": f"S{source_index}",
        "rank": item.get("rank", source_index),
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "collection": collection,
        "chunk_type": chunk_type,
        "parent_heading": parent_heading,
        "full_text": text,
        "text": trim_text(text, max_text_chars),
        "metadata": metadata,
        "score": item.get("score"),
        "distance": item.get("distance"),
        "rrf_score": item.get("rrf_score"),
        "dense_rank": item.get("dense_rank"),
        "bm25_rank": item.get("bm25_rank"),
        "dense_score": item.get("dense_score"),
        "bm25_score": item.get("bm25_score"),
        "rank_before_cross_encoder": item.get("rank_before_cross_encoder"),
        "rank_before_rerank": item.get("rank_before_rerank"),
        "cross_encoder_score": item.get("cross_encoder_score"),
        "cross_encoder_raw_score": item.get("cross_encoder_raw_score"),
        "cross_encoder_available": item.get("cross_encoder_available"),
        "rerank_score": item.get("rerank_score"),
        "reranker": item.get("reranker"),
        "reranker_mode": item.get("reranker_mode"),
        "reranker_model_name": item.get("reranker_model_name"),
        "reranker_error": item.get("reranker_error"),
        "remote_rerank_latency_seconds": item.get("remote_rerank_latency_seconds"),
        "candidate_pool_size": item.get("candidate_pool_size"),
        "prefilter_score": item.get("prefilter_score"),
        "prefilter_selected": item.get("prefilter_selected"),
        "rank_after_prefilter": item.get("rank_after_prefilter"),
        "cross_encoder_input_size": item.get("cross_encoder_input_size"),
        "retrieval_source": item.get("retrieval_source"),
        "retrieval_sources": item.get("retrieval_sources", []),
        "retrieval_channels": item.get("retrieval_channels", []),
        "retriever": item.get("retriever", ""),
        "requested_banks": item.get("requested_banks", []),
        "candidate_banks": item.get("candidate_banks", []),
        "bank_filter_applied": item.get("bank_filter_applied", False),
    }


def format_context_for_llm(
    results: List[Dict[str, Any]],
    max_total_chars: int = 15000,
) -> str:
    blocks: List[str] = []
    total_chars = 0

    for item in results:
        header = (
            f"[{item['source_id']}] "
            f"collection={item.get('collection')} | "
            f"doc_id={item.get('doc_id')} | "
            f"chunk_type={item.get('chunk_type')} | "
            f"heading={item.get('parent_heading')}"
        )

        full_text = item.get("full_text") or item.get("text", "")
        block = f"{header}\n{full_text}"

        if total_chars + len(block) > max_total_chars:
            remaining = max_total_chars - total_chars
            if remaining <= 300:
                break
            block = block[:remaining].rstrip() + "..."

        blocks.append(block)
        total_chars += len(block)
        if total_chars >= max_total_chars:
            break

    return "\n\n" + ("\n\n" + "-" * 80 + "\n\n").join(blocks)


def build_source_summary(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sources = []
    for item in results:
        sources.append({
            "source_id": item.get("source_id"),
            "rank": item.get("rank"),
            "collection": item.get("collection"),
            "doc_id": item.get("doc_id"),
            "chunk_id": item.get("chunk_id"),
            "chunk_type": item.get("chunk_type"),
            "parent_heading": item.get("parent_heading"),
            "rrf_score": item.get("rrf_score"),
            "dense_rank": item.get("dense_rank"),
            "bm25_rank": item.get("bm25_rank"),
            "cross_encoder_score": item.get("cross_encoder_score"),
            "cross_encoder_available": item.get("cross_encoder_available"),
            "rerank_score": item.get("rerank_score"),
            "reranker": item.get("reranker"),
            "reranker_mode": item.get("reranker_mode"),
            "reranker_model_name": item.get("reranker_model_name"),
            "remote_rerank_latency_seconds": item.get("remote_rerank_latency_seconds"),
            "candidate_pool_size": item.get("candidate_pool_size"),
            "prefilter_score": item.get("prefilter_score"),
            "prefilter_selected": item.get("prefilter_selected"),
            "rank_after_prefilter": item.get("rank_after_prefilter"),
            "cross_encoder_input_size": item.get("cross_encoder_input_size"),
            "retrieval_source": item.get("retrieval_source"),
            "retrieval_sources": item.get("retrieval_sources", []),
            "retrieval_channels": item.get("retrieval_channels", []),
            "retriever": item.get("retriever"),
            "requested_banks": item.get("requested_banks", []),
            "candidate_banks": item.get("candidate_banks", []),
            "bank_filter_applied": item.get("bank_filter_applied", False),
        })
    return sources


class RetrievalService:
    """
    RetrievalService không dùng marker để định tuyến.

    Nếu service_factory truyền external ResultReranker vào, service này sẽ dùng external reranker.
    Đây là đường chạy cần thiết để two-stage rerank hoạt động:
        60 candidates -> ResultReranker fast prefilter -> 16 candidates -> remote cross-encoder.
    """

    def __init__(
        self,
        config: Optional[RetrievalServiceConfig] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        reranker: Optional[Any] = None,
    ):
        self.config = config or RetrievalServiceConfig()

        self.dense_retriever = dense_retriever or DenseRetriever(
            persist_dir=self.config.chroma_dir,
            collection_name=self.config.chroma_collection,
            model_name=self.config.embedding_model_name,
            device=self.config.device,
        )

        self.bm25_retriever = bm25_retriever or BM25Retriever(
            index_path=self.config.bm25_index_path,
            auto_load=True,
        )

        self.external_reranker = reranker
        self.cross_encoder_reranker = None

        if self.external_reranker is not None:
            print("[RetrievalService] Using external reranker: ResultReranker")
        else:
            print("[RetrievalService] No external reranker; using RRF fallback")

    def count(self) -> Dict[str, int]:
        return {
            "dense": self.dense_retriever.count(),
            "bm25": self.bm25_retriever.count(),
        }

    def _active_reranker_available(self) -> bool:
        if self.external_reranker is not None:
            cross_encoder = getattr(self.external_reranker, "cross_encoder", None)
            return bool(getattr(cross_encoder, "available", False))
        return False

    def _active_reranker_model_name(self) -> str:
        if self.external_reranker is not None:
            cross_encoder = getattr(self.external_reranker, "cross_encoder", None)
            return str(
                getattr(cross_encoder, "model_name", None)
                or getattr(getattr(self.external_reranker, "config", None), "model_name", None)
                or self.config.reranker_model_name
            )
        return "none"

    def _active_reranker_name(self) -> str:
        if self.external_reranker is not None:
            return "external_result_reranker"
        return "rrf_only"

    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if self.external_reranker is not None:
            return self.external_reranker.rerank(
                query=query,
                results=candidates,
                top_k=top_k,
            )

        candidates = [dict(item) for item in candidates]
        candidates.sort(key=base_candidate_score, reverse=True)
        output = candidates[:top_k]
        for rank, item in enumerate(output, start=1):
            item["rank"] = rank
            item["rerank_score"] = base_candidate_score(item)
            item["reranker"] = "rrf_only"
        return output

    def search(
        self,
        query: str,
        collection: Optional[str] = "auto",
        top_k: Optional[int] = None,
        use_reranker: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        # collection is kept for backward compatibility. RetrievalService now
        # always uses multi-source retrieval and lets reranking choose evidence.
        final_top_k = top_k or self.config.default_top_k
        return self.search_multi_source(
            query=query,
            top_k=final_top_k,
            use_reranker=use_reranker,
        )

    def search_multi_source(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_reranker: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        final_top_k = top_k or self.config.default_top_k
        all_candidates: List[Dict[str, Any]] = []

        for source_collection in self.config.multi_source_collections:
            source_results = self._search_source(
                query=query,
                collection=source_collection,
                top_k=self.config.per_source_top_k,
            )
            for item in source_results:
                copied = dict(item)
                copied["retrieval_source"] = source_collection
                all_candidates.append(copied)

        deduped = deduplicate_candidates(all_candidates)
        deduped = filter_candidates_by_requested_bank(
            candidates=deduped,
            query=query,
        )
        should_rerank = bool(use_reranker)
        if should_rerank:
            reranked = self._rerank_candidates(
                query=query,
                candidates=deduped,
                top_k=final_top_k,
            )
        else:
            rerank_input.sort(key=base_candidate_score, reverse=True)
            reranked = rerank_input[:final_top_k]
            for rank, item in enumerate(reranked, start=1):
                item["rank"] = rank
                item["rerank_score"] = base_candidate_score(item)
                item["reranker"] = "rrf_only"

        return self._normalize_final_results(reranked)

    def _search_source(self, query: str, collection: Optional[str], top_k: int) -> List[Dict[str, Any]]:
        """
        Search một source bằng dense + BM25 + RRF.
        """
        collection_norm = str(collection).strip().lower()

        if collection_norm in {"legal", "fee_rate", "product", "banking_knowledge"}:
            where = {"collection": collection_norm}
        else:
            where = None

        dense_results = self.dense_retriever.search(
            query=query,
            top_k=self.config.dense_top_k,
            where=where,
        )

        bm25_results = self.bm25_retriever.search(
            query=query,
            top_k=self.config.bm25_top_k,
            where=where,
        )

        fused = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            rrf_k=self.config.rrf_k,
            dense_weight=self.config.dense_weight,
            bm25_weight=self.config.bm25_weight,
            top_k=top_k,
        )

        for item in fused:
            item["retrieval_source"] = collection_norm or "all"

        return fused

    def _normalize_final_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            normalize_result_item(
                item=item,
                source_index=idx,
                max_text_chars=self.config.max_context_chars_per_chunk,
            )
            for idx, item in enumerate(results, start=1)
        ]

    def retrieve_for_rag(
        self,
        query: str,
        collection: Optional[str] = "auto",
        top_k: Optional[int] = None,
        use_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        final_top_k = top_k or self.config.default_top_k

        results = self.search_multi_source(
            query=query,
            top_k=final_top_k,
            use_reranker=use_reranker,
        )

        context = format_context_for_llm(
            results=results,
            max_total_chars=self.config.max_total_context_chars,
        )

        sources = build_source_summary(results)

        return {
            "query": query,
            "retrieval_query": query,
            "requested_collection": collection,
            "resolved_collection": "multi_source",
            "query_analysis": {
                "strategy": "multi_source_external_reranker_two_stage",
                "uses_marker_routing": False,
                "multi_source_collections": list(self.config.multi_source_collections),
                "per_source_top_k": self.config.per_source_top_k,
                "rerank_input_limit": self.config.rerank_input_limit,
                "max_dedup_candidates": self.config.max_dedup_candidates,
                "final_top_k": final_top_k,
                "cross_encoder_enabled": self.config.cross_encoder_reranker_enabled,
                "cross_encoder_available": self._active_reranker_available(),
                "reranker_model_name": self._active_reranker_model_name(),
                "active_reranker": self._active_reranker_name(),
                "requested_banks": detect_requested_banks(query),
            },
            "num_results": len(results),
            "results": results,
            "context": context,
            "sources": sources,
        }
