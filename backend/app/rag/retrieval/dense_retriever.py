# src/retrieval/dense_retriever.py

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.rag.indexing.embeddings import LocalEmbeddingModel, build_embedding_model
from app.rag.indexing.chroma_store import ChromaVectorStore


class DenseRetriever:
    """
    Dense Retriever dùng:
    - SentenceTransformer embedding model
    - Chroma vector database

    Dùng tốt cho truy vấn ngữ nghĩa:
    - quy định thẩm định cho vay
    - điều kiện vay vốn
    - hồ sơ vay mua nhà
    - nghĩa vụ trả nợ
    """

    def __init__(
        self,
        persist_dir: Union[str, Path] = "data/indexes/chroma",
        collection_name: str = "banking_documents",
        embedding_model: Optional[LocalEmbeddingModel] = None,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        batch_size: int = 16,
        normalize_embeddings: bool = True,
    ):
        if embedding_model is None:
            embedding_model = build_embedding_model(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
            )

        self.embedding_model = embedding_model

        self.store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model=self.embedding_model,
            distance_metric="cosine",
        )

    def count(self) -> int:
        return self.store.count()

    def search(
        self,
        query: str,
        top_k: int = 12,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:

        results = self.store.query(
            query_text=query,
            top_k=top_k,
            where=where,
        )

        for r in results:
            r["retriever"] = "dense"
            r["dense_rank"] = r.get("rank")
            r["dense_score"] = r.get("score")
            r["bm25_rank"] = None
            r["bm25_score"] = None

        return results
