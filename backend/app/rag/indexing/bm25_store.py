# src/indexing/bm25_store.py

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from rank_bm25 import BM25Okapi


# ============================================================
# IO HELPERS
# ============================================================

def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}, line {line_no}: {e}")

    return records


# ============================================================
# TOKENIZER
# ============================================================

VIETNAMESE_STOPWORDS = {
    "và", "của", "cho", "là", "có", "các", "một", "những", "được",
    "trong", "với", "theo", "tại", "từ", "đến", "về", "này", "đó",
    "khi", "nếu", "thì", "hoặc", "không", "phải", "để", "bằng",
    "trên", "dưới", "ra", "vào", "sau", "trước", "như", "nào",
}


def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_vi(text: Any, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenizer đơn giản cho tiếng Việt.
    Mục tiêu của BM25 ở đây là bắt keyword chính xác:
    - điều luật
    - tên ngân hàng
    - phí
    - lãi suất
    - hồ sơ
    - điều kiện
    """
    text = normalize_text(text)

    tokens = re.findall(
        r"[a-zA-ZÀ-Ỵà-ỹ0-9]+(?:[-_/][a-zA-ZÀ-Ỵà-ỹ0-9]+)*",
        text,
        flags=re.UNICODE,
    )

    if remove_stopwords:
        tokens = [
            t for t in tokens
            if t not in VIETNAMESE_STOPWORDS and len(t) > 1
        ]

    return tokens


def build_searchable_text(chunk: Dict[str, Any]) -> str:
    """
    Gộp text + một số metadata quan trọng để BM25 bắt keyword tốt hơn.
    """
    text = chunk.get("text", "")
    metadata = chunk.get("metadata") or {}

    fields = [
        chunk.get("doc_id", ""),
        chunk.get("collection", ""),
        chunk.get("chunk_type", ""),
        metadata.get("parent_heading", ""),
        metadata.get("source_file", ""),
        metadata.get("doc_title", ""),
        metadata.get("title", ""),
        metadata.get("bank", ""),
        metadata.get("ngan_hang", ""),
        metadata.get("Nhóm", ""),
        metadata.get("Nhóm dịch vụ", ""),
        metadata.get("Mục phí", ""),
        metadata.get("Mục phí đầy đủ", ""),
        text,
    ]

    return "\n".join(str(x) for x in fields if x is not None and str(x).strip())


# ============================================================
# FILTER HELPERS
# ============================================================

def metadata_match(
    metadata: Dict[str, Any],
    where: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Filter đơn giản kiểu Chroma:
    where={"collection": "legal"}
    where={"chunk_type": "table_row"}
    """
    if not where:
        return True

    for key, expected in where.items():
        actual = metadata.get(key)

        if actual is None:
            return False

        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False

    return True


# ============================================================
# BM25 STORE
# ============================================================

class BM25Store:
    """
    BM25 lexical index cho banking chunks.

    Dùng để bổ sung cho dense retrieval:
    - tốt với keyword chính xác
    - tốt với số điều luật
    - tốt với tên phí, tên ngân hàng, lãi suất
    """

    def __init__(
        self,
        index_path: Union[str, Path] = "data/indexes/bm25/bm25_index.pkl",
        remove_stopwords: bool = True,
    ):
        self.index_path = Path(index_path)
        self.remove_stopwords = remove_stopwords

        self.chunks: List[Dict[str, Any]] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    # --------------------------------------------------------
    # Build / save / load
    # --------------------------------------------------------

    def build_from_chunks(self, chunks: Sequence[Dict[str, Any]]) -> None:
        self.chunks = list(chunks)

        self.corpus_tokens = [
            tokenize_vi(
                build_searchable_text(chunk),
                remove_stopwords=self.remove_stopwords,
            )
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def build_from_jsonl(self, chunk_path: Union[str, Path]) -> None:
        chunks = read_jsonl(chunk_path)
        self.build_from_chunks(chunks)

    def save(self, index_path: Optional[Union[str, Path]] = None) -> None:
        path = Path(index_path) if index_path else self.index_path
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "remove_stopwords": self.remove_stopwords,
            "chunks": self.chunks,
            "corpus_tokens": self.corpus_tokens,
        }

        with path.open("wb") as f:
            pickle.dump(payload, f)

    def load(self, index_path: Optional[Union[str, Path]] = None) -> None:
        path = Path(index_path) if index_path else self.index_path

        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")

        with path.open("rb") as f:
            payload = pickle.load(f)

        self.remove_stopwords = payload["remove_stopwords"]
        self.chunks = payload["chunks"]
        self.corpus_tokens = payload["corpus_tokens"]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def count(self) -> int:
        return len(self.chunks)

    # --------------------------------------------------------
    # Search
    # --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if self.bm25 is None:
            raise ValueError("BM25 index is not built/loaded.")

        query_tokens = tokenize_vi(
            query,
            remove_stopwords=self.remove_stopwords,
        )

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        candidates = []

        for idx, score in enumerate(scores):
            chunk = self.chunks[idx]
            metadata = dict(chunk.get("metadata") or {})

            metadata.update({
                "chunk_id": chunk.get("chunk_id"),
                "doc_id": chunk.get("doc_id"),
                "collection": chunk.get("collection"),
                "chunk_type": chunk.get("chunk_type"),
                "chunk_index": chunk.get("chunk_index"),
            })

            if not metadata_match(metadata, where):
                continue

            if score <= 0:
                continue

            candidates.append((idx, float(score), chunk, metadata))

        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[:top_k]

        results = []

        for rank, (idx, score, chunk, metadata) in enumerate(candidates, start=1):
            results.append({
                "rank": rank,
                "id": chunk.get("chunk_id"),
                "chunk_id": chunk.get("chunk_id"),
                "doc_id": chunk.get("doc_id"),
                "collection": chunk.get("collection"),
                "chunk_type": chunk.get("chunk_type"),
                "parent_heading": metadata.get("parent_heading", ""),
                "score": score,
                "distance": None,
                "text": chunk.get("text", ""),
                "metadata": metadata,
                "retriever": "bm25",
            })

        return results
