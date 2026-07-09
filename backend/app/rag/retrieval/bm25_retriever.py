# src/retrieval/bm25_retriever.py

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.rag.indexing.bm25_store import BM25Store


class BM25Retriever:
    """
    BM25 Retriever dùng lexical search.

    Dùng tốt cho:
    - tên điều luật cụ thể
    - từ khóa chính xác
    - tên ngân hàng
    - tên loại phí
    - mức lãi suất
    - cụm như: "Điều 17", "Phí QLTK", "PGBank", "BIDV"
    """

    def __init__(
        self,
        index_path: Union[str, Path] = "data/indexes/bm25/bm25_index.pkl",
        auto_load: bool = True,
    ):
        self.index_path = Path(index_path)
        self.store = BM25Store(index_path=self.index_path)

        if auto_load:
            self.load()

    def load(self) -> None:
        self.store.load(self.index_path)

    def count(self) -> int:
        return self.store.count()

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        results = self.store.search(
            query=query,
            top_k=top_k,
            where=where,
        )

        for r in results:
            r["retriever"] = "bm25"
            r["bm25_rank"] = r.get("rank")
            r["bm25_score"] = r.get("score")
            r["dense_rank"] = None
            r["dense_score"] = None

        return results
