# src/ingestion/chunker.py

from __future__ import annotations

import json
import re
import hashlib
from pathlib import Path
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import pandas as pd

from app.rag.ingestion.table_extractor import build_table_row_chunks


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


def token_estimate(text: Any) -> int:
    if text is None:
        return 0

    return len(
        re.findall(
            r"\w+|[^\w\s]",
            str(text),
            flags=re.UNICODE,
        )
    )


def sha_id(*parts: Any, n: int = 10) -> str:
    raw = "||".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:n]


def split_sentences(text: str) -> List[str]:
    text = normalize_ws(text)

    parts = re.split(
        r"(?<=[.!?…])\s+(?=[A-ZÀ-Ỵ0-9])",
        text,
    )

    return [p.strip() for p in parts if p.strip()]


# ============================================================
# TEXT CHUNKING
# ============================================================

def chunk_long_text(
    text: str,
    max_tokens: int = 650,
    overlap_tokens: int = 90,
) -> List[str]:
    """
    Chia text dài theo paragraph.
    Nếu paragraph quá dài thì chia tiếp theo câu.
    Có overlap để tránh mất ngữ cảnh.
    """
    text = normalize_ws(text)

    if not text:
        return []

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    units = []

    for p in paragraphs:
        if token_estimate(p) > max_tokens:
            units.extend(split_sentences(p))
        else:
            units.append(p)

    chunks = []
    current = []
    current_tokens = 0

    for unit in units:
        unit_tokens = token_estimate(unit)

        if not current:
            current = [unit]
            current_tokens = unit_tokens
            continue

        if current_tokens + unit_tokens <= max_tokens:
            current.append(unit)
            current_tokens += unit_tokens
        else:
            chunks.append("\n\n".join(current).strip())

            overlap = []
            overlap_count = 0

            for prev in reversed(current):
                t = token_estimate(prev)

                if overlap_count + t > overlap_tokens:
                    break

                overlap.append(prev)
                overlap_count += t

            current = list(reversed(overlap)) + [unit]
            current_tokens = overlap_count + unit_tokens

    if current:
        chunks.append("\n\n".join(current).strip())

    return [c for c in chunks if c.strip()]


# ============================================================
# STRUCTURE-AWARE SPLIT
# ============================================================

ARTICLE_PAT = re.compile(
    r"(?im)^(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+([^\n]{3,200})$"
)


def normalize_article_boundaries(text: str) -> str:
    """
    Đưa tiêu đề Điều bị dính giữa dòng về đầu dòng riêng.
    """
    text = normalize_ws(text)

    text = re.sub(
        r"(?<=[.;:!?])\s+(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+",
        r"\n\n\1 \2. ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"(?<=[\)])\s+(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+",
        r"\n\n\1 \2. ",
        text,
        flags=re.IGNORECASE,
    )

    return normalize_ws(text)


def normalize_article_heading(
    title_word: str,
    article_no: str,
    title_text: str,
) -> str:
    article_no = str(article_no).strip()
    title_text = normalize_ws(title_text)

    return f"Điều {article_no}. {title_text}"


def split_by_article(text: str) -> List[Dict[str, Any]]:
    """
    Tách văn bản theo Điều.
    """
    text = normalize_article_boundaries(text)
    matches = list(ARTICLE_PAT.finditer(text))

    if len(matches) < 2:
        return []

    sections = []

    preamble = text[:matches[0].start()].strip()

    if token_estimate(preamble) >= 80:
        sections.append({
            "heading": "Phần mở đầu / căn cứ ban hành",
            "article_no": None,
            "text": preamble,
        })

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        title_word = m.group(1)
        article_no = m.group(2)
        title_text = m.group(3)

        heading = normalize_article_heading(
            title_word=title_word,
            article_no=article_no,
            title_text=title_text,
        )

        sections.append({
            "heading": heading,
            "article_no": article_no,
            "text": text[start:end].strip(),
        })

    return sections


def split_by_numbered_sections(text: str) -> List[Dict[str, Any]]:
    """
    Fallback cho tài liệu sản phẩm không có cấu trúc Điều.
    """
    text = normalize_ws(text)

    pat = re.compile(
        r"(?m)^(\d+\.\s+[^\n]{5,160})$"
    )

    matches = list(pat.finditer(text))

    if len(matches) < 4:
        return []

    sections = []

    preamble = text[:matches[0].start()].strip()

    if token_estimate(preamble) >= 80:
        sections.append({
            "heading": "Phần mở đầu",
            "article_no": None,
            "text": preamble,
        })

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        sections.append({
            "heading": m.group(1).strip(),
            "article_no": None,
            "text": text[start:end].strip(),
        })

    return sections


# ============================================================
# HEADING PREFIX HELPERS
# ============================================================

def normalize_for_compare(text: Any) -> str:
    text = normalize_ws(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_already_has_heading(
    chunk_text: str,
    parent_heading: Optional[str],
) -> bool:
    if not parent_heading:
        return True

    chunk_norm = normalize_for_compare(chunk_text)
    heading_norm = normalize_for_compare(parent_heading)

    if chunk_norm.startswith(heading_norm):
        return True

    m = re.match(
        r"(?i)^\s*(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+(.{3,200})",
        chunk_text,
    )

    h = re.match(
        r"(?i)^\s*(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+(.{3,200})",
        parent_heading,
    )

    if m and h:
        return m.group(2).lower() == h.group(2).lower()

    return False


def prefix_heading_if_needed(
    chunk_text: str,
    parent_heading: Optional[str],
) -> str:
    chunk_text = normalize_ws(chunk_text)

    if parent_heading:
        heading = normalize_ws(parent_heading)

        if heading and not text_already_has_heading(chunk_text, heading):
            return heading + "\n\n" + chunk_text

    return chunk_text


def count_article_headings_in_text(text: str) -> int:
    """
    Chỉ đếm tiêu đề Điều thật sự ở đầu dòng.
    Không đếm tham chiếu kiểu 'khoản 1 Điều 7'.
    """
    text = normalize_ws(text)

    matches = re.findall(
        r"(?im)^\s*(ĐIỀU|Điều)\s+\d+[a-zA-Z]?\.\s+[^\n]{3,200}$",
        text,
    )

    return len(matches)


# ============================================================
# STRATEGY
# ============================================================

def infer_strategy(doc: Dict[str, Any]) -> str:
    metadata = doc.get("metadata") or {}

    collection = str(doc.get("collection") or metadata.get("collection") or "").lower()
    domain = str(metadata.get("domain", "")).lower()
    doc_type = str(metadata.get("doc_type", "")).lower()

    table_records = doc.get("table_records") or []
    has_tables = len(table_records) > 0

    if has_tables or collection == "fee_rate" or "bieu_phi" in domain or "lai_suat" in domain:
        return "fee_rate_hybrid"

    if (
        collection == "legal"
        or metadata.get("legal_id")
        or doc_type in {"thong_tu", "luat", "nghi_dinh", "quyet_dinh"}
    ):
        return "legal_article"

    return "product_section"


# ============================================================
# FEE-RATE TABLE ROW FORMATTERS
# ============================================================

def get_first_nonempty(record: Dict[str, Any], *keys: str) -> str:
    """
    Lấy giá trị đầu tiên khác rỗng trong record theo danh sách key.
    Dùng để chống lệch tên cột giữa các bảng phí/lãi suất.
    """
    if not isinstance(record, dict):
        return ""

    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return normalize_ws(value)

    return ""


def normalize_fee_condition_tag(text: Any) -> str:
    """
    Sinh nhãn điều kiện ngắn để dùng làm metadata/filter/boost sau này.
    Không thay thế text gốc, chỉ bổ sung metadata phẳng.
    """
    value = normalize_ws(text).lower()

    if not value:
        return ""

    condition_patterns = [
        ("cung_dia_ban", ["cùng địa bàn"]),
        ("khac_dia_ban", ["khác địa bàn"]),
        ("dat_coc", ["đặt cọc"]),
        ("thanh_toan_lan_dau", ["thanh toán lần đầu"]),
        ("thue_mua", ["thuê mua"]),
        ("trong_ngay", ["trong ngày"]),
        ("nguon_tien_chuyen_den", ["nguồn tiền chuyển đến"]),
        ("ha_noi_ho_chi_minh", ["hà nội", "hồ chí minh"]),
        ("private", ["private"]),
        ("premier", ["premier"]),
        ("ngan_han", ["ngắn hạn"]),
        ("trung_han", ["trung hạn"]),
        ("dai_han", ["dài hạn"]),
        ("qua_han", ["quá hạn"]),
        ("cham_tra_lai", ["chậm trả lãi"]),
    ]

    tags = []
    for tag, phrases in condition_patterns:
        if any(p in value for p in phrases):
            tags.append(tag)

    return ",".join(tags)


def format_fee_rate_table_row(record: Dict[str, Any]) -> str:
    """
    Format lại table_row theo kiểu inverted pyramid.

    Thay vì để metadata dài ở đầu:
        Ngân hàng -> Tài liệu -> Nhóm -> Mục phí -> Mức phí

    Đổi thành:
        Mục phí/điều kiện -> Mức phí/đáp án -> Ngữ cảnh

    Cách này giúp BM25, dense retrieval và reranker nhìn thấy điều kiện
    quan trọng và đáp án ngay từ đầu chunk.
    """
    record = record or {}

    bank = get_first_nonempty(record, "Ngân hàng", "Bank")
    document = get_first_nonempty(record, "Tài liệu", "Document")
    doc_type = get_first_nonempty(record, "Loại", "doc_type")
    group = get_first_nonempty(record, "Nhóm")
    service_group = get_first_nonempty(record, "Nhóm dịch vụ")
    parent_fee = get_first_nonempty(record, "Mục phí cha")

    fee_item = get_first_nonempty(
        record,
        "Mục phí đầy đủ",
        "Mục phí",
        "Tên phí",
        "Nội dung",
    )

    normal_fee = get_first_nonempty(
        record,
        "Mức phí áp dụng cho KHCN thông thường (chưa gồm VAT)",
        "Mức phí áp dụng cho KHCN thông thường",
        "Mức phí",
        "Phí",
    )

    premier_fee = get_first_nonempty(
        record,
        "Mức phí dành cho KHCC Premier và Premier Elite (chưa gồm VAT)",
        "Mức phí dành cho KHCC Premier và Premier Elite",
    )

    private_fee = get_first_nonempty(
        record,
        "Mức phí dành cho KHCC hạng Private (chưa gồm VAT)",
        "Mức phí dành cho KHCC hạng Private",
    )

    note = get_first_nonempty(record, "Ghi chú", "Lưu ý")

    customer_type = get_first_nonempty(record, "Đối tượng khách hàng")
    term = get_first_nonempty(record, "Kỳ hạn")
    loan_term = get_first_nonempty(record, "Thời hạn khoản vay T", "Thời hạn khoản vay")

    interest_base = get_first_nonempty(
        record,
        "Lãi suất cơ sở áp dụng (%/năm)",
        "Lãi suất cơ sở",
        "Mức lãi suất",
    )

    interest_formula = get_first_nonempty(
        record,
        "Lãi suất cho vay",
        "Công thức",
        "Cách tính",
    )

    lines: List[str] = []

    if fee_item:
        lines.append(f"Điều kiện giao dịch / Mục phí: {fee_item}.")

    condition_parts = []

    if customer_type:
        condition_parts.append(f"Đối tượng khách hàng: {customer_type}")

    if term:
        condition_parts.append(f"Kỳ hạn: {term}")

    if loan_term:
        condition_parts.append(f"Thời hạn khoản vay: {loan_term}")

    if condition_parts:
        lines.append("Điều kiện áp dụng: " + "; ".join(condition_parts) + ".")

    if normal_fee:
        lines.append(f"Mức phí KHCN thông thường: {normal_fee}.")

    if premier_fee:
        lines.append(f"Mức phí Premier/Premier Elite: {premier_fee}.")

    if private_fee:
        lines.append(f"Mức phí Private: {private_fee}.")

    if interest_base:
        suffix = "" if "%" in interest_base else "%/năm"
        lines.append(f"Lãi suất cơ sở áp dụng: {interest_base}{suffix}.")

    if interest_formula:
        lines.append(f"Cách xác định lãi suất/công thức: {interest_formula}.")

    if note:
        lines.append(f"Ghi chú: {note}.")

    context_parts = []

    if bank:
        context_parts.append(f"Ngân hàng: {bank}")

    if service_group:
        context_parts.append(f"Nhóm dịch vụ: {service_group}")

    if group:
        context_parts.append(f"Nhóm: {group}")

    if parent_fee:
        context_parts.append(f"Mục phí cha: {parent_fee}")

    if doc_type:
        context_parts.append(f"Loại tài liệu: {doc_type}")

    if document:
        context_parts.append(f"Tài liệu: {document}")

    if context_parts:
        lines.append("Ngữ cảnh: " + "; ".join(context_parts) + ".")

    used_keys = {
        "Ngân hàng", "Bank", "Tài liệu", "Document", "Loại", "doc_type", "Nhóm",
        "Nhóm dịch vụ", "Mục phí cha", "Mục phí đầy đủ", "Mục phí", "Tên phí", "Nội dung",
        "Mức phí áp dụng cho KHCN thông thường (chưa gồm VAT)",
        "Mức phí áp dụng cho KHCN thông thường", "Mức phí", "Phí",
        "Mức phí dành cho KHCC Premier và Premier Elite (chưa gồm VAT)",
        "Mức phí dành cho KHCC Premier và Premier Elite",
        "Mức phí dành cho KHCC hạng Private (chưa gồm VAT)",
        "Mức phí dành cho KHCC hạng Private", "Ghi chú", "Lưu ý",
        "Đối tượng khách hàng", "Kỳ hạn", "Thời hạn khoản vay T", "Thời hạn khoản vay",
        "Lãi suất cơ sở áp dụng (%/năm)", "Lãi suất cơ sở", "Mức lãi suất",
        "Lãi suất cho vay", "Công thức", "Cách tính",
    }

    extra_parts = []
    for key, value in record.items():
        if key in used_keys:
            continue
        if value is None or not str(value).strip():
            continue
        extra_parts.append(f"{key}: {normalize_ws(value)}")

    if extra_parts:
        extra_text = "; ".join(extra_parts)
        lines.append("Thông tin bổ sung: " + extra_text[:1200] + ".")

    if not lines:
        lines.append(" | ".join([
            f"{k}: {v}"
            for k, v in record.items()
            if v is not None and str(v).strip()
        ]))

    return normalize_ws("\n".join(lines))


def build_fee_rate_flat_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten một số field nghiệp vụ quan trọng của table_record thành metadata phẳng.
    Các field này giúp debug, filter hoặc boost sau rerank thuận tiện hơn.
    """
    record = record or {}

    fee_item = get_first_nonempty(
        record,
        "Mục phí đầy đủ",
        "Mục phí",
        "Tên phí",
        "Nội dung",
    )

    normal_fee = get_first_nonempty(
        record,
        "Mức phí áp dụng cho KHCN thông thường (chưa gồm VAT)",
        "Mức phí áp dụng cho KHCN thông thường",
        "Mức phí",
        "Phí",
    )

    interest_base = get_first_nonempty(
        record,
        "Lãi suất cơ sở áp dụng (%/năm)",
        "Lãi suất cơ sở",
        "Mức lãi suất",
    )

    answer_value = normal_fee or interest_base

    flat = {
        "text_format_version": "table_row_inverted_v1",
        "bank": get_first_nonempty(record, "Ngân hàng", "Bank"),
        "fee_doc_type": get_first_nonempty(record, "Loại", "doc_type"),
        "fee_group": get_first_nonempty(record, "Nhóm"),
        "service_group": get_first_nonempty(record, "Nhóm dịch vụ"),
        "fee_item": fee_item,
        "normal_fee": normal_fee,
        "premier_fee": get_first_nonempty(
            record,
            "Mức phí dành cho KHCC Premier và Premier Elite (chưa gồm VAT)",
            "Mức phí dành cho KHCC Premier và Premier Elite",
        ),
        "private_fee": get_first_nonempty(
            record,
            "Mức phí dành cho KHCC hạng Private (chưa gồm VAT)",
            "Mức phí dành cho KHCC hạng Private",
        ),
        "interest_base": interest_base,
        "customer_type": get_first_nonempty(record, "Đối tượng khách hàng"),
        "term": get_first_nonempty(record, "Kỳ hạn"),
        "loan_term": get_first_nonempty(record, "Thời hạn khoản vay T", "Thời hạn khoản vay"),
        "answer_value": answer_value,
        "condition_tag": normalize_fee_condition_tag(" ".join([
            fee_item,
            get_first_nonempty(record, "Ghi chú", "Lưu ý"),
            get_first_nonempty(record, "Đối tượng khách hàng"),
            get_first_nonempty(record, "Kỳ hạn"),
            get_first_nonempty(record, "Thời hạn khoản vay T", "Thời hạn khoản vay"),
        ])),
    }

    return {
        k: v
        for k, v in flat.items()
        if v is not None and str(v).strip()
    }


# ============================================================
# BUILD CHUNKS FOR ONE DOC
# ============================================================

def build_chunks_for_doc(
    doc: Dict[str, Any],
    max_tokens: int = 650,
    overlap_tokens: int = 90,
) -> List[Dict[str, Any]]:
    """
    Build chunks cho một document đã clean.
    """
    doc_id = doc.get("doc_id")

    if not doc_id:
        doc_id = sha_id(doc.get("text", ""))

    collection = doc.get("collection", "unknown")
    metadata = dict(doc.get("metadata") or {})
    text = normalize_ws(doc.get("text", ""))

    strategy = infer_strategy(doc)

    chunks = []
    chunk_index = 0

    def add_chunk(
        chunk_text: str,
        chunk_type: str,
        parent_heading: Optional[str] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ):
        nonlocal chunk_index

        chunk_text = normalize_ws(chunk_text)

        if not chunk_text:
            return

        chunk_text = prefix_heading_if_needed(chunk_text, parent_heading)

        chunk_metadata = {
            **metadata,
            "collection": collection,
            "source_doc_id": doc_id,
            "chunk_type": chunk_type,
            "chunk_index": chunk_index,
            "parent_heading": parent_heading,
            "chunk_token_estimate": token_estimate(chunk_text),
            "chunk_char_count": len(chunk_text),
            "chunking_strategy": strategy,
        }

        if extra_meta:
            chunk_metadata.update(extra_meta)

        chunks.append({
            "chunk_id": None,
            "doc_id": doc_id,
            "collection": collection,
            "chunk_index": chunk_index,
            "chunk_type": chunk_type,
            "text": chunk_text,
            "metadata": chunk_metadata,
        })

        chunk_index += 1

    # --------------------------------------------------------
    # Case 1: Biểu phí / lãi suất
    # --------------------------------------------------------
    if strategy == "fee_rate_hybrid":
        # Text mô tả chung
        for c in chunk_long_text(
            text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ):
            add_chunk(
                chunk_text=c,
                chunk_type="text",
                parent_heading="Nội dung biểu phí / lãi suất",
            )

        # Dòng bảng riêng
        table_chunks = build_table_row_chunks(
            doc,
            start_index=chunk_index,
        )

        for tc in table_chunks:
            tc_metadata = tc.get("metadata") or {}
            record = tc_metadata.get("table_record") or tc.get("table_record") or {}

            # Với table_row, ưu tiên tạo text mới từ record gốc theo kiểu:
            # Mục phí/điều kiện -> Mức phí/đáp án -> Ngữ cảnh.
            # Không prefix "Bảng phí / lãi suất" vào đầu table_row để tránh làm loãng
            # tín hiệu quan trọng như "cùng địa bàn", "mức phí", "miễn phí".
            if isinstance(record, dict) and record:
                tc["text"] = format_fee_rate_table_row(record)
                tc_metadata.update(build_fee_rate_flat_metadata(record))
            else:
                tc["text"] = normalize_ws(tc.get("text", ""))

            tc_metadata["chunk_token_estimate"] = token_estimate(tc["text"])
            tc_metadata["chunk_char_count"] = len(tc["text"])
            tc_metadata["chunking_strategy"] = strategy
            tc_metadata["chunk_index"] = chunk_index
            tc_metadata["text_format_version"] = "table_row_inverted_v1"

            tc["metadata"] = tc_metadata
            tc["chunk_index"] = chunk_index

            chunks.append(tc)
            chunk_index += 1

        return chunks

    # --------------------------------------------------------
    # Case 2: Legal / Product
    # --------------------------------------------------------
    sections = split_by_article(text)

    if not sections and strategy == "product_section":
        sections = split_by_numbered_sections(text)

    if not sections:
        sections = [{
            "heading": "Nội dung tài liệu",
            "article_no": None,
            "text": text,
        }]

    for section in sections:
        section_text = section["text"]
        heading = section.get("heading")
        article_no = section.get("article_no")

        subchunks = chunk_long_text(
            section_text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        for sub_idx, c in enumerate(subchunks):
            add_chunk(
                chunk_text=c,
                chunk_type="article" if article_no else "section",
                parent_heading=heading,
                extra_meta={
                    "article_no": article_no,
                    "subchunk_index_in_section": sub_idx,
                    "section_token_estimate": token_estimate(section_text),
                },
            )

    return chunks


# ============================================================
# POST-PROCESS
# ============================================================

def deduplicate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    dedup_chunks = []

    for ch in chunks:
        key = (
            ch.get("doc_id"),
            hashlib.sha1(ch.get("text", "").encode("utf-8")).hexdigest(),
        )

        if key in seen:
            continue

        seen.add(key)
        dedup_chunks.append(ch)

    return dedup_chunks


def merge_short_chunks(
    chunks: List[Dict[str, Any]],
    min_tokens: int = 50,
) -> List[Dict[str, Any]]:
    """
    Gộp chunk quá ngắn với chunk trước đó trong cùng document.
    Không gộp table_row.
    """
    merged = []

    for ch in chunks:
        tok = ch.get("metadata", {}).get(
            "chunk_token_estimate",
            token_estimate(ch.get("text", "")),
        )

        can_merge = (
            tok < min_tokens
            and ch.get("chunk_type") != "table_row"
            and len(merged) > 0
            and merged[-1].get("doc_id") == ch.get("doc_id")
            and merged[-1].get("chunk_type") == ch.get("chunk_type")
        )

        if can_merge:
            prev = merged[-1]

            prev["text"] = normalize_ws(prev["text"]) + "\n\n" + normalize_ws(ch["text"])

            prev["metadata"]["chunk_token_estimate"] = token_estimate(prev["text"])
            prev["metadata"]["chunk_char_count"] = len(prev["text"])

            old_heading = prev["metadata"].get("parent_heading")
            new_heading = ch["metadata"].get("parent_heading")
            merged_headings = prev["metadata"].get("merged_headings", [])

            if old_heading and old_heading not in merged_headings:
                merged_headings.append(old_heading)

            if new_heading and new_heading not in merged_headings:
                merged_headings.append(new_heading)

            prev["metadata"]["merged_headings"] = merged_headings
            prev["metadata"]["merged_from_short_chunk"] = True

        else:
            merged.append(ch)

    return merged


def reindex_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Đánh lại chunk_index và chunk_id sau deduplicate/merge.
    """
    final_chunks = []
    doc_counter = {}

    for ch in chunks:
        doc_id = ch["doc_id"]
        idx = doc_counter.get(doc_id, 0)
        doc_counter[doc_id] = idx + 1

        ch["chunk_index"] = idx
        ch["metadata"]["chunk_index"] = idx
        ch["metadata"]["chunk_token_estimate"] = token_estimate(ch["text"])
        ch["metadata"]["chunk_char_count"] = len(ch["text"])

        ch["chunk_id"] = f"{doc_id}__{idx:04d}__{sha_id(doc_id, idx, ch['text'], n=8)}"

        final_chunks.append(ch)

    return final_chunks


# ============================================================
# BUILD ALL CHUNKS
# ============================================================

def build_all_chunks(
    docs: Iterable[Dict[str, Any]],
    max_tokens: int = 650,
    overlap_tokens: int = 90,
    min_tokens_to_merge: int = 50,
    deduplicate: bool = True,
    merge_short: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build chunks cho toàn bộ documents.

    Returns:
        all_chunks, doc_report
    """
    all_chunks = []
    doc_report = []

    for doc in docs:
        chunks = build_chunks_for_doc(
            doc,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        all_chunks.extend(chunks)

        doc_report.append({
            "collection": doc.get("collection"),
            "doc_id": doc.get("doc_id"),
            "text_chars": len(doc.get("text", "")),
            "num_chunks_before_postprocess": len(chunks),
            "has_table_records": len(doc.get("table_records") or []) > 0,
            "num_table_records": len(doc.get("table_records") or []),
        })

    if deduplicate:
        all_chunks = deduplicate_chunks(all_chunks)

    if merge_short:
        all_chunks = merge_short_chunks(
            all_chunks,
            min_tokens=min_tokens_to_merge,
        )

    all_chunks = reindex_chunks(all_chunks)

    chunk_count_after = Counter([ch["doc_id"] for ch in all_chunks])

    for row in doc_report:
        row["num_chunks_after_postprocess"] = chunk_count_after.get(row["doc_id"], 0)

    return all_chunks, doc_report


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


def write_jsonl(
    records: Iterable[Dict[str, Any]],
    output_path: Union[str, Path],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# QUALITY REPORT
# ============================================================

def build_chunk_report(
    chunks: List[Dict[str, Any]],
) -> pd.DataFrame:
    rows = []

    for ch in chunks:
        token_count = ch["metadata"]["chunk_token_estimate"]
        article_count = count_article_headings_in_text(ch["text"])

        rows.append({
            "collection": ch["collection"],
            "doc_id": ch["doc_id"],
            "chunk_id": ch["chunk_id"],
            "chunk_type": ch["chunk_type"],
            "tokens": token_count,
            "chars": ch["metadata"]["chunk_char_count"],
            "parent_heading": ch["metadata"].get("parent_heading"),
            "merged_headings": ch["metadata"].get("merged_headings"),
            "article_count_in_text": article_count,
            "too_short": token_count < (20 if ch["chunk_type"] == "table_row" else 50),
            "too_long": token_count > 850,
            "multi_article_suspect": (
                ch["chunk_type"] == "article"
                and article_count >= 2
            ),
            "text_format_version": ch["metadata"].get("text_format_version"),
            "condition_tag": ch["metadata"].get("condition_tag"),
            "fee_item": ch["metadata"].get("fee_item"),
            "answer_value": ch["metadata"].get("answer_value"),
        })

    return pd.DataFrame(rows)


def build_chunk_summary(
    chunks: List[Dict[str, Any]],
    doc_report: List[Dict[str, Any]],
    df_report: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    if df_report is None:
        df_report = build_chunk_report(chunks)

    if len(df_report) == 0:
        return {
            "num_docs": len(doc_report),
            "num_chunks": 0,
            "chunks_by_collection": {},
            "chunks_by_type": {},
            "token_min": 0,
            "token_median": 0,
            "token_max": 0,
            "too_short_count": 0,
            "too_long_count": 0,
            "multi_article_suspect_count": 0,
            "unique_chunk_id": True,
            "table_row_inverted_count": 0,
        }

    table_row_inverted_count = 0
    if "text_format_version" in df_report.columns:
        table_row_inverted_count = int((df_report["text_format_version"] == "table_row_inverted_v1").sum())

    return {
        "num_docs": len(doc_report),
        "num_chunks": len(chunks),
        "chunks_by_collection": dict(Counter(df_report["collection"])),
        "chunks_by_type": dict(Counter(df_report["chunk_type"])),
        "token_min": int(df_report["tokens"].min()),
        "token_median": float(df_report["tokens"].median()),
        "token_max": int(df_report["tokens"].max()),
        "too_short_count": int(df_report["too_short"].sum()),
        "too_long_count": int(df_report["too_long"].sum()),
        "multi_article_suspect_count": int(df_report["multi_article_suspect"].sum()),
        "unique_chunk_id": bool(df_report["chunk_id"].is_unique),
        "table_row_inverted_count": table_row_inverted_count,
    }


def save_chunk_outputs(
    chunks: List[Dict[str, Any]],
    doc_report: List[Dict[str, Any]],
    output_dir: Union[str, Path],
    chunk_filename: str = "banking_documents_chunks.jsonl",
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_path = output_dir / chunk_filename
    report_path = output_dir / "chunking_report.csv"
    doc_report_path = output_dir / "chunking_doc_report.csv"
    summary_path = output_dir / "chunking_summary.json"

    write_jsonl(chunks, chunk_path)

    df_report = build_chunk_report(chunks)
    df_doc_report = pd.DataFrame(doc_report)

    df_report.to_csv(report_path, index=False, encoding="utf-8-sig")
    df_doc_report.to_csv(doc_report_path, index=False, encoding="utf-8-sig")

    summary = build_chunk_summary(
        chunks=chunks,
        doc_report=doc_report,
        df_report=df_report,
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return {
        "chunk_path": str(chunk_path),
        "report_path": str(report_path),
        "doc_report_path": str(doc_report_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def chunk_jsonl_file(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    max_tokens: int = 650,
    overlap_tokens: int = 90,
    min_tokens_to_merge: int = 50,
) -> Dict[str, Any]:
    """
    Hàm chính để gọi từ script.
    """
    docs = read_jsonl(input_path)

    chunks, doc_report = build_all_chunks(
        docs,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        min_tokens_to_merge=min_tokens_to_merge,
        deduplicate=True,
        merge_short=True,
    )

    return save_chunk_outputs(
        chunks=chunks,
        doc_report=doc_report,
        output_dir=output_dir,
    )
