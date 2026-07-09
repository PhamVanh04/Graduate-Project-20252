# src/indexing/chroma_store.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from tqdm import tqdm

from app.rag.indexing.embeddings import LocalEmbeddingModel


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
# METADATA CLEANING FOR CHROMA
# ============================================================

def sanitize_metadata_value(value: Any) -> Any:
    """
    Chroma metadata nên ưu tiên scalar:
    str, int, float, bool.

    Với dict/list, convert sang JSON string để tránh lỗi tương thích.
    """
    if value is None:
        return ""

    if isinstance(value, (str, int, float, bool)):
        return value

    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    metadata = metadata or {}

    cleaned = {}

    for k, v in metadata.items():
        if k is None:
            continue

        key = str(k)

        if not key:
            continue

        cleaned[key] = sanitize_metadata_value(v)

    return cleaned


def chunk_to_chroma_item(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chuẩn hóa chunk object thành item để add vào Chroma.
    """
    chunk_id = chunk.get("chunk_id")

    if not chunk_id:
        raise ValueError("Chunk missing chunk_id")

    text = chunk.get("text") or ""

    metadata = dict(chunk.get("metadata") or {})

    # Đảm bảo các field quan trọng luôn có trong metadata
    metadata.update({
        "chunk_id": chunk_id,
        "doc_id": chunk.get("doc_id", metadata.get("source_doc_id", "")),
        "collection": chunk.get("collection", metadata.get("collection", "")),
        "chunk_type": chunk.get("chunk_type", metadata.get("chunk_type", "")),
        "chunk_index": chunk.get("chunk_index", metadata.get("chunk_index", 0)),
    })

    return {
        "id": str(chunk_id),
        "document": str(text),
        "metadata": sanitize_metadata(metadata),
    }


# ============================================================
# CHROMA VECTOR STORE
# ============================================================

class ChromaVectorStore:
    """
    Wrapper đơn giản cho ChromaDB.

    Chức năng:
    - tạo collection local persistent
    - add chunks
    - query bằng embedding
    - filter theo metadata
    """

    def __init__(
        self,
        persist_dir: Union[str, Path] = "data/indexes/chroma",
        collection_name: str = "banking_documents",
        embedding_model: Optional[LocalEmbeddingModel] = None,
        distance_metric: str = "cosine",
    ):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "Bạn chưa cài chromadb. Hãy chạy: pip install chromadb"
            ) from e

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.distance_metric = distance_metric

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir)
        )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": self.distance_metric,
                "description": "CrediGuide banking documents vector index",
            },
        )

    # --------------------------------------------------------
    # Collection management
    # --------------------------------------------------------

    def count(self) -> int:
        return int(self.collection.count())

    def reset_collection(self) -> None:
        """
        Xóa collection hiện tại và tạo lại.
        Dùng khi rebuild index từ đầu.
        """
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": self.distance_metric,
                "description": "CrediGuide banking documents vector index",
            },
        )

    # --------------------------------------------------------
    # Add chunks
    # --------------------------------------------------------

    def add_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> None:
        """
        Add chunks vào Chroma.

        chunks cần có:
        - chunk_id
        - text
        - metadata
        """
        if self.embedding_model is None:
            raise ValueError("embedding_model is required to add chunks with embeddings.")

        items = [chunk_to_chroma_item(ch) for ch in chunks]

        iterator = range(0, len(items), batch_size)

        if show_progress:
            iterator = tqdm(iterator, desc="Adding chunks to Chroma")

        for start in iterator:
            batch = items[start:start + batch_size]

            ids = [x["id"] for x in batch]
            documents = [x["document"] for x in batch]
            metadatas = [x["metadata"] for x in batch]

            embeddings = self.embedding_model.embed_documents(
                documents,
                batch_size=batch_size,
            )

            # Dùng upsert để chạy lại script không bị lỗi trùng id
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )

    def add_chunks_from_jsonl(
        self,
        chunk_path: Union[str, Path],
        batch_size: int = 64,
        reset: bool = True,
    ) -> int:
        """
        Load chunks từ JSONL và add vào Chroma.
        """
        chunks = read_jsonl(chunk_path)

        if reset:
            self.reset_collection()

        self.add_chunks(
            chunks=chunks,
            batch_size=batch_size,
            show_progress=True,
        )

        return self.count()

    # --------------------------------------------------------
    # Query
    # --------------------------------------------------------

    def query(
        self,
        query_text: str,
        top_k: int = 12,
        where: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Search top_k chunks.

        where ví dụ:
        {"collection": "legal"}
        {"chunk_type": "table_row"}
        """
        if self.embedding_model is None:
            raise ValueError("embedding_model is required for query.")

        query_embedding = self.embedding_model.embed_query(query_text)

        include = ["documents", "metadatas", "distances"]

        if include_embeddings:
            include.append("embeddings")

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=include,
        )

        return self._format_query_result(result)

    def _format_query_result(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chroma trả về dạng nested list theo từng query.
        Hàm này flatten kết quả của 1 query.
        """
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        output = []

        for i in range(len(ids)):
            metadata = metadatas[i] if i < len(metadatas) else {}
            distance = distances[i] if i < len(distances) else None

            output.append({
                "rank": i + 1,
                "id": ids[i],
                "chunk_id": metadata.get("chunk_id", ids[i]),
                "doc_id": metadata.get("doc_id", ""),
                "collection": metadata.get("collection", ""),
                "chunk_type": metadata.get("chunk_type", ""),
                "parent_heading": metadata.get("parent_heading", ""),
                "distance": distance,
                "score": None if distance is None else 1 - float(distance),
                "text": documents[i],
                "metadata": metadata,
            })

        return output
