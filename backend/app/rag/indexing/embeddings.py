# src/indexing/embeddings.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np


# ============================================================
# CONFIG
# ============================================================

@dataclass
class EmbeddingConfig:
    """
    Cấu hình embedding model.

    Gợi ý model:
    - BAAI/bge-m3: mạnh, đa ngôn ngữ, phù hợp tiếng Việt, nhưng nặng hơn.
    - intfloat/multilingual-e5-base: khá tốt, nhẹ hơn bge-m3.
    - sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2: nhẹ, chạy nhanh.
    """
    model_name: str = "BAAI/bge-m3"
    device: Optional[str] = None  # None = auto, hoặc "cpu", "cuda"
    batch_size: int = 16
    normalize_embeddings: bool = True

    # Một số model E5 thường nên dùng prefix.
    # Với bge-m3 có thể để rỗng.
    document_prefix: str = ""
    query_prefix: str = ""


# ============================================================
# EMBEDDING MODEL
# ============================================================

class LocalEmbeddingModel:
    """
    Wrapper cho sentence-transformers.

    Dùng cho:
    - embed_documents(): embedding chunks để lưu vào vector DB
    - embed_query(): embedding câu hỏi để search
    """

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Bạn chưa cài sentence-transformers. "
                "Hãy chạy: pip install sentence-transformers"
            ) from e

        if self.config.device:
            self.model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
            )
        else:
            self.model = SentenceTransformer(self.config.model_name)

    def _prepare_texts(
        self,
        texts: Union[str, Sequence[str]],
        prefix: str = "",
    ) -> List[str]:
        if isinstance(texts, str):
            texts = [texts]

        prepared = []

        for text in texts:
            text = "" if text is None else str(text)
            text = text.strip()

            if prefix:
                text = prefix + text

            prepared.append(text)

        return prepared

    def encode(
        self,
        texts: Union[str, Sequence[str]],
        prefix: str = "",
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Encode text thành numpy array shape:
        - single text: (1, dim)
        - list texts: (n, dim)
        """
        prepared = self._prepare_texts(texts, prefix=prefix)

        if not prepared:
            return np.empty((0, 0), dtype=np.float32)

        embeddings = self.model.encode(
            prepared,
            batch_size=batch_size or self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=len(prepared) >= 64,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        return embeddings

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Embed danh sách documents/chunks.
        Output dạng list[list[float]] để đưa vào Chroma.
        """
        embeddings = self.encode(
            texts,
            prefix=self.config.document_prefix,
            batch_size=batch_size,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Embed một câu hỏi.
        """
        embedding = self.encode(
            [query],
            prefix=self.config.query_prefix,
            batch_size=1,
        )
        return embedding[0].tolist()

    def get_dimension(self) -> int:
        """
        Lấy số chiều embedding.
        """
        test_vec = self.embed_query("test")
        return len(test_vec)


# ============================================================
# FACTORY HELPERS
# ============================================================

def build_embedding_model(
    model_name: str = "BAAI/bge-m3",
    device: Optional[str] = None,
    batch_size: int = 16,
    normalize_embeddings: bool = True,
    document_prefix: str = "",
    query_prefix: str = "",
) -> LocalEmbeddingModel:
    config = EmbeddingConfig(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )

    return LocalEmbeddingModel(config=config)