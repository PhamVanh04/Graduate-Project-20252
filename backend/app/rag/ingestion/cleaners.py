# src/ingestion/cleaners.py

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


# ============================================================
# CLEANING STATS
# ============================================================

@dataclass
class CleaningStats:
    doc_id: str
    collection: str
    source_file: str
    chars_before: int
    chars_after: int
    empty_after_cleaning: bool
    num_table_records: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================
# BASIC TEXT CLEANING
# ============================================================

def normalize_unicode(text: Any) -> str:
    """
    Chuẩn hóa Unicode về NFC để tiếng Việt ổn định hơn.
    """
    if text is None:
        return ""

    text = str(text)
    return unicodedata.normalize("NFC", text)


def remove_control_chars(text: str) -> str:
    """
    Xóa control characters, giữ lại \n và \t.
    """
    text = normalize_unicode(text)

    cleaned = []

    for ch in text:
        if ch in {"\n", "\t"}:
            cleaned.append(ch)
        elif unicodedata.category(ch).startswith("C"):
            cleaned.append(" ")
        else:
            cleaned.append(ch)

    return "".join(cleaned)


def normalize_newlines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text


def normalize_spaces(text: str) -> str:
    """
    Chuẩn hóa space nhưng giữ paragraph.
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_html_tags(text: str) -> str:
    """
    Xóa HTML tag nếu text còn chứa HTML.
    """
    text = normalize_unicode(text)

    if "<html" not in text.lower() and not re.search(r"<[a-zA-Z][^>]*>", text):
        return text

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        return soup.get_text(separator="\n")
    except ImportError:
        text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
        text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", "\n", text)
        return text


def remove_common_page_artifacts(text: str) -> str:
    """
    Xóa các artifact phổ biến: số trang, file URL, header thời gian export.
    Thiết kế vừa phải, không xóa mạnh để tránh mất nội dung pháp lý.
    """
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        raw = line
        s = line.strip()

        if not s:
            cleaned_lines.append("")
            continue

        # Page number: "1", "- 1 -", "Trang 1", "Page 1 of 10"
        if re.fullmatch(r"-?\s*\d{1,4}\s*-?", s):
            continue

        if re.fullmatch(r"(?i)(trang|page)\s+\d+(\s*/\s*\d+|\s+of\s+\d+)?", s):
            continue

        # Local browser export artifact
        if s.lower().startswith("file:///"):
            continue

        # Timestamp artifact, ví dụ: "17:47 29/3/26 CrediGuide4"
        if re.fullmatch(r"\d{1,2}:\d{2}\s+\d{1,2}/\d{1,2}/\d{2,4}.*", s):
            continue

        cleaned_lines.append(raw)

    return "\n".join(cleaned_lines)


def normalize_quotes_and_symbols(text: str) -> str:
    replacements = {
        "\u00a0": " ",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
    }

    for src, tgt in replacements.items():
        text = text.replace(src, tgt)

    return text


def normalize_bullets(text: str) -> str:
    """
    Chuẩn hóa bullet unicode về dấu '-'.
    """
    text = re.sub(r"^[ \t]*[•●▪▫◦]\s*", "- ", text, flags=re.MULTILINE)
    return text


def fix_hyphenated_linebreaks(text: str) -> str:
    """
    Sửa trường hợp từ bị ngắt dòng bằng dấu '-'.
    Ví dụ: "ngân-\nhàng" -> "ngân hàng"
    """
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text, flags=re.UNICODE)
    return text


# ============================================================
# LEGAL / BANKING STRUCTURE CLEANING
# ============================================================

ARTICLE_HEADING_PATTERN = re.compile(
    r"(?im)^\s*(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)\.\s+([^\n]{3,200})\s*$"
)


def normalize_article_boundaries(text: str) -> str:
    """
    Đưa tiêu đề Điều bị dính giữa dòng về đầu dòng riêng.

    Ví dụ:
    "... nội dung. Điều 32. Lệ phí cấp Giấy phép ..."
    ->
    "... nội dung.

    Điều 32. Lệ phí cấp Giấy phép ..."

    Hàm này dùng được trước khi chunking.
    """
    text = normalize_spaces(normalize_newlines(text))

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

    return normalize_spaces(text)


def normalize_legal_headings(text: str) -> str:
    """
    Chuẩn hóa nhẹ heading pháp lý.
    Không ép lowercase/uppercase để tránh làm mất dạng văn bản gốc.
    """
    text = normalize_article_boundaries(text)

    # Đảm bảo trước "Mục", "Chương" nếu đứng sau dấu câu có xuống dòng.
    text = re.sub(
        r"(?<=[.;:!?])\s+(CHƯƠNG|Chương)\s+([IVXLCDM\d]+)",
        r"\n\n\1 \2",
        text,
    )

    text = re.sub(
        r"(?<=[.;:!?])\s+(MỤC|Mục)\s+(\d+)",
        r"\n\n\1 \2",
        text,
    )

    return normalize_spaces(text)


def should_keep_line_break_after(line: str) -> bool:
    """
    Những dòng này nên giữ xuống dòng, không nối với dòng sau.
    """
    s = line.strip()

    if not s:
        return True

    patterns = [
        r"^(ĐIỀU|Điều)\s+\d+[a-zA-Z]?\.",
        r"^(CHƯƠNG|Chương)\s+",
        r"^(MỤC|Mục)\s+\d+",
        r"^\d+\.",
        r"^[a-zA-ZđĐ]\)",
        r"^- ",
        r"^\|.*\|$",
    ]

    return any(re.search(p, s) for p in patterns)


def join_broken_lines(text: str, aggressive: bool = False) -> str:
    """
    Nối các dòng bị vỡ do OCR/PDF.

    aggressive=False: chỉ clean nhẹ, an toàn hơn.
    aggressive=True: nối dòng mạnh hơn cho file OCR bị xuống dòng lung tung.
    """
    if not aggressive:
        return text

    lines = text.split("\n")
    output = []
    buffer = ""

    for line in lines:
        s = line.strip()

        if not s:
            if buffer:
                output.append(buffer.strip())
                buffer = ""
            output.append("")
            continue

        if not buffer:
            buffer = s
            continue

        prev = buffer.strip()

        if should_keep_line_break_after(prev) or should_keep_line_break_after(s):
            output.append(prev)
            buffer = s
            continue

        if prev.endswith((".", ":", ";", "!", "?", "...")):
            output.append(prev)
            buffer = s
        else:
            buffer = prev + " " + s

    if buffer:
        output.append(buffer.strip())

    return "\n".join(output)


# ============================================================
# TABLE RECORD CLEANING
# ============================================================

def clean_cell_value(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return value

    text = normalize_unicode(str(value))
    text = remove_control_chars(text)
    text = normalize_quotes_and_symbols(text)
    text = normalize_spaces(text)

    if text.lower() in {"nan", "none", "null", ""}:
        return None

    return text


def clean_table_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean từng cell trong record bảng.
    """
    cleaned = {}

    for k, v in record.items():
        key = normalize_spaces(normalize_unicode(str(k)))
        val = clean_cell_value(v)

        if key and val is not None:
            cleaned[key] = val

    return cleaned


def table_record_to_text(
    record: Dict[str, Any],
    prefix_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Convert record bảng thành text dùng cho chunk table_row.
    """
    parts = []

    prefix_metadata = prefix_metadata or {}

    for k, v in prefix_metadata.items():
        if v is not None and str(v).strip():
            parts.append(f"{k}: {v}")

    for k, v in record.items():
        if v is not None and str(v).strip():
            parts.append(f"{k}: {v}")

    return " | ".join(parts)


def clean_table_records(
    table_records: List[Dict[str, Any]],
    doc_metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Clean table_records theo format:
    {
      "record": {...},
      "record_text": "...",
      "page": ...,
      "row_index": ...
    }
    """
    doc_metadata = doc_metadata or {}
    cleaned_records = []

    prefix_metadata = {}

    # Các metadata này hữu ích khi truy vấn phí/lãi suất.
    for key in ["bank", "ngan_hang", "title", "doc_title", "doc_type", "group", "category"]:
        if key in doc_metadata:
            prefix_metadata[key] = doc_metadata[key]

    for tr in table_records or []:
        tr = dict(tr)

        record = tr.get("record")

        if isinstance(record, dict):
            cleaned_record = clean_table_record(record)
        else:
            cleaned_record = {}

        record_text = tr.get("record_text")

        if record_text:
            record_text = clean_text_for_rag(record_text, aggressive=False)
        elif cleaned_record:
            record_text = table_record_to_text(
                cleaned_record,
                prefix_metadata=prefix_metadata,
            )
        else:
            record_text = ""

        tr["record"] = cleaned_record
        tr["record_text"] = record_text

        if record_text:
            cleaned_records.append(tr)

    return cleaned_records


# ============================================================
# MAIN CLEANING FUNCTIONS
# ============================================================

def clean_text_for_rag(
    text: Any,
    collection: Optional[str] = None,
    aggressive: bool = False,
) -> str:
    """
    Hàm clean chính cho text trước khi chunking.

    collection:
    - legal
    - fee_rate
    - product
    """
    text = normalize_unicode(text)
    text = strip_html_tags(text)
    text = remove_control_chars(text)
    text = normalize_newlines(text)
    text = normalize_quotes_and_symbols(text)
    text = normalize_bullets(text)
    text = remove_common_page_artifacts(text)
    text = fix_hyphenated_linebreaks(text)
    text = join_broken_lines(text, aggressive=aggressive)

    if collection in {"legal", "product"}:
        text = normalize_legal_headings(text)

    text = normalize_spaces(text)

    return text


def clean_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    metadata = dict(metadata or {})

    cleaned = {}

    for k, v in metadata.items():
        key = normalize_spaces(normalize_unicode(str(k)))

        if isinstance(v, str):
            val = normalize_spaces(normalize_unicode(v))
        else:
            val = v

        if key and val is not None:
            cleaned[key] = val

    return cleaned


def clean_document(
    doc: Union[Dict[str, Any], Any],
    aggressive: bool = False,
) -> Dict[str, Any]:
    """
    Clean một document.
    Nhận được cả dict hoặc SourceDocument dataclass.
    """
    if hasattr(doc, "to_dict"):
        data = doc.to_dict()
    else:
        data = dict(doc)

    doc_id = data.get("doc_id", "")
    collection = data.get("collection", "unknown")
    source_file = data.get("source_file", "")

    metadata = clean_metadata(data.get("metadata") or {})
    text_before = data.get("text", "")
    chars_before = len(str(text_before))

    text_after = clean_text_for_rag(
        text_before,
        collection=collection,
        aggressive=aggressive,
    )

    table_records = clean_table_records(
        data.get("table_records") or [],
        doc_metadata=metadata,
    )

    data["text"] = text_after
    data["metadata"] = metadata
    data["table_records"] = table_records

    # Đồng bộ một số metadata quan trọng
    data["metadata"]["collection"] = collection
    data["metadata"]["source_file"] = metadata.get("source_file", source_file)
    data["metadata"]["char_count_after_cleaning"] = len(text_after)

    return data


def clean_documents(
    docs: Iterable[Union[Dict[str, Any], Any]],
    aggressive: bool = False,
) -> List[Dict[str, Any]]:
    """
    Clean nhiều document.
    """
    return [
        clean_document(doc, aggressive=aggressive)
        for doc in docs
    ]


def build_cleaning_report(cleaned_docs: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sinh report đơn giản sau cleaning.
    """
    rows = []

    for doc in cleaned_docs:
        text = doc.get("text", "")
        metadata = doc.get("metadata") or {}

        row = CleaningStats(
            doc_id=str(doc.get("doc_id", "")),
            collection=str(doc.get("collection", metadata.get("collection", "unknown"))),
            source_file=str(doc.get("source_file", metadata.get("source_file", ""))),
            chars_before=int(metadata.get("char_count_before_cleaning", 0)),
            chars_after=len(text),
            empty_after_cleaning=len(text.strip()) == 0,
            num_table_records=len(doc.get("table_records") or []),
        ).to_dict()

        rows.append(row)

    return rows


def save_cleaned_jsonl(
    cleaned_docs: Iterable[Dict[str, Any]],
    output_path: Union[str, Path],
) -> None:
    """
    Ghi cleaned docs ra JSONL.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for doc in cleaned_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def save_cleaning_report_csv(
    report_rows: List[Dict[str, Any]],
    output_path: Union[str, Path],
) -> None:
    """
    Lưu cleaning report ra CSV.
    """
    import pandas as pd

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(report_rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")