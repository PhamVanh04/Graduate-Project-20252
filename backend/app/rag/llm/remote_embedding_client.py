# src/llm/remote_embedding_client.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import requests


@dataclass
class RemoteEmbeddingConfig:
    base_url: str
    timeout: int = 120
    normalize_embeddings: bool = True
    batch_size: int = 16


class RemoteEmbeddingModel:
    """
    Embedding client ở máy local gọi endpoint /embed trên Colab.

    Interface giống LocalEmbeddingModel:
    - embed_query(query) -> List[float]
    - embed_documents(texts) -> List[List[float]]
    """

    def __init__(self, config: RemoteEmbeddingConfig):
        self.config = config
        self.base_url = config.base_url.rstrip("/")

    def health(self) -> Dict[str, Any]:
        response = requests.get(
            f"{self.base_url}/health",
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        return response.json()

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        if isinstance(texts, str):
            texts = [texts]

        payload = {
            "texts": [str(t or "") for t in texts],
            "normalize_embeddings": self.config.normalize_embeddings,
            "batch_size": batch_size or self.config.batch_size,
        }

        response = requests.post(
            f"{self.base_url}/embed",
            json=payload,
            timeout=self.config.timeout,
        )
        response.raise_for_status()

        data = response.json()
        return data["embeddings"]

    def embed_query(self, query: str) -> List[float]:
        embeddings = self.embed_documents([query])
        return embeddings[0]

    def get_dimension(self) -> int:
        embeddings = self.embed_documents(["test"])
        return len(embeddings[0])