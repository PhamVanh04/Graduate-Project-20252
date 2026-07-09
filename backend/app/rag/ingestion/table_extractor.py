# src/ingestion/table_extractor.py

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


# ============================================================
# BASIC UTILS
# ============================================================

def normalize_ws(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_cell(value: Any) -> Optional[str]:
    """
    Chuẩn hóa một ô trong bảng.
    """
    if value is None:
        return None

    text = normalize_ws(value)

    if not text:
        return None

    if text.lower() in {"nan", "none", "null", "n/a", "na"}:
        return None

    return text


def clean_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean một dòng bảng dạng dict.
    """
    cleaned = {}

    for k, v in (record or {}).items():
        key = clean_cell(k)
        val = clean_cell(v)

        if key and val:
            cleaned[key] = val

    return cleaned


# ============================================================
# METADATA PREFIX
# ============================================================

def extract_prefix_metadata(doc: Dict[str, Any]) -> Dict[str, Any]:
    """
    Lấy metadata quan trọng để prefix vào table row.
    Mục tiêu: mỗi dòng bảng vẫn đủ ngữ cảnh khi retrieve riêng.
    """
    metadata = doc.get("metadata") or {}

    prefix = {}

    candidate_keys = [
        "bank",
        "ngan_hang",
        "Ngân hàng",
        "title",
        "doc_title",
        "Tài liệu",
        "doc_type",
        "Loại",
        "group",
        "Nhóm",
        "category",
        "Nhóm dịch vụ",
    ]

    for key in candidate_keys:
        if key in metadata and metadata[key] is not None:
            prefix[key] = metadata[key]

    # Fallback từ source_file/doc_id nếu thiếu title
    if "Tài liệu" not in prefix and "title" not in prefix and "doc_title" not in prefix:
        if metadata.get("source_file"):
            prefix["Tài liệu"] = metadata.get("source_file")
        elif doc.get("source_file"):
            prefix["Tài liệu"] = doc.get("source_file")
        elif doc.get("doc_id"):
            prefix["Tài liệu"] = doc.get("doc_id")

    return prefix


def record_to_text(
    record: Dict[str, Any],
    prefix_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Convert một record bảng thành text tuyến tính.
    """
    parts = []

    prefix_metadata = prefix_metadata or {}

    for k, v in prefix_metadata.items():
        key = clean_cell(k)
        val = clean_cell(v)

        if key and val:
            parts.append(f"{key}: {val}")

    for k, v in record.items():
        key = clean_cell(k)
        val = clean_cell(v)

        if key and val:
            parts.append(f"{key}: {val}")

    return " | ".join(parts)


# ============================================================
# TABLE RECORD NORMALIZATION
# ============================================================

def normalize_table_record(
    tr: Dict[str, Any],
    doc: Dict[str, Any],
    row_index_fallback: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Chuẩn hóa một table_record về format thống nhất:

    {
      "record": {...},
      "record_text": "...",
      "page": ...,
      "table_index": ...,
      "row_index": ...
    }
    """
    tr = dict(tr or {})

    record = tr.get("record")

    if isinstance(record, dict):
        cleaned_record = clean_record(record)
    else:
        cleaned_record = {}

    record_text = clean_cell(tr.get("record_text"))

    prefix = extract_prefix_metadata(doc)

    if not record_text and cleaned_record:
        record_text = record_to_text(
            cleaned_record,
            prefix_metadata=prefix,
        )

    if not record_text:
        return None

    normalized = {
        "record": cleaned_record,
        "record_text": record_text,
        "page": tr.get("page"),
        "table_index": tr.get("table_index"),
        "row_index": tr.get("row_index", row_index_fallback),
    }

    # Giữ lại các field phụ nếu có
    for k, v in tr.items():
        if k not in normalized:
            normalized[k] = v

    return normalized


def normalize_table_records(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa toàn bộ table_records của một document.
    """
    records = []

    for i, tr in enumerate(doc.get("table_records") or []):
        normalized = normalize_table_record(
            tr=tr,
            doc=doc,
            row_index_fallback=i,
        )

        if normalized:
            records.append(normalized)

    return records


# ============================================================
# TABLE ROW CHUNK BUILDER
# ============================================================

def build_table_row_chunks(
    doc: Dict[str, Any],
    start_index: int = 0,
) -> List[Dict[str, Any]]:
    """
    Sinh raw table row chunk objects.
    Chunker chính sẽ gắn chunk_id/reindex sau.
    """
    doc_id = doc.get("doc_id")
    collection = doc.get("collection", "unknown")
    metadata = dict(doc.get("metadata") or {})

    table_records = normalize_table_records(doc)

    chunks = []

    for i, tr in enumerate(table_records):
        record_text = normalize_ws(tr.get("record_text"))

        if not record_text:
            continue

        chunk_index = start_index + i

        chunk_metadata = {
            **metadata,
            "collection": collection,
            "source_doc_id": doc_id,
            "chunk_type": "table_row",
            "chunk_index": chunk_index,
            "parent_heading": "Bảng phí / lãi suất",
            "page": tr.get("page"),
            "table_index": tr.get("table_index"),
            "row_index": tr.get("row_index"),
            "table_record": tr.get("record"),
        }

        chunks.append({
            "chunk_id": None,
            "doc_id": doc_id,
            "collection": collection,
            "chunk_index": chunk_index,
            "chunk_type": "table_row",
            "text": record_text,
            "metadata": chunk_metadata,
        })

    return chunks