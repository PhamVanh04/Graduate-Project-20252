# src/ingestion/loaders.py

from __future__ import annotations

import json
import re
import hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Union

import pandas as pd


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class SourceDocument:
    """
    Chuẩn biểu diễn 1 tài liệu sau khi load.

    Các bước phía sau như cleaner, chunker, indexer nên dùng object này
    hoặc dict sinh từ object này.
    """
    doc_id: str
    text: str
    collection: str = "unknown"
    source_path: str = ""
    source_file: str = ""
    file_ext: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    table_records: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


# ============================================================
# BASIC UTILS
# ============================================================

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".html",
    ".htm",
}

STRUCTURED_EXTENSIONS = {
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
}

OPTIONAL_EXTENSIONS = {
    ".pdf",
}
SKIP_FILE_PATTERNS = [
    "cleaning_report",
    "metadata",
    "table_records",
    "chunking_report",
    "chunking_summary",
    "chunking_doc_report",
    "quality_report",
    "report",
    "__MACOSX",
]


def should_skip_file(path: Union[str, Path]) -> bool:
    """
    Bỏ qua các file kỹ thuật/report/metadata không phải tài liệu nghiệp vụ.
    """
    path = Path(path)
    name = path.name.lower()
    stem = path.stem.lower()

    for pattern in SKIP_FILE_PATTERNS:
        if pattern.lower() in name or pattern.lower() in stem:
            return True

    # Bỏ qua file tạm
    if name.startswith("~$") or name.startswith("."):
        return True

    return False

SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | STRUCTURED_EXTENSIONS | OPTIONAL_EXTENSIONS


def read_text_with_fallback(path: Union[str, Path]) -> str:
    """
    Đọc file text với nhiều encoding phổ biến.
    Hữu ích khi tài liệu tiếng Việt có encoding không đồng nhất.
    """
    path = Path(path)

    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1258",
        "cp1252",
        "latin-1",
    ]

    last_error = None

    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Cannot decode file {path}. Last error: {last_error}",
    )


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: Union[str, Path]) -> None:
    """
    Ghi list/dòng dict ra JSONL.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Đọc JSONL thành list dict.
    """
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


def slugify(text: str, max_length: int = 120) -> str:
    """
    Tạo slug ngắn, an toàn cho id/file name.
    Không dùng để thay thế metadata gốc.
    """
    text = str(text).strip().lower()

    vietnamese_map = {
        "à": "a", "á": "a", "ạ": "a", "ả": "a", "ã": "a",
        "â": "a", "ầ": "a", "ấ": "a", "ậ": "a", "ẩ": "a", "ẫ": "a",
        "ă": "a", "ằ": "a", "ắ": "a", "ặ": "a", "ẳ": "a", "ẵ": "a",
        "è": "e", "é": "e", "ẹ": "e", "ẻ": "e", "ẽ": "e",
        "ê": "e", "ề": "e", "ế": "e", "ệ": "e", "ể": "e", "ễ": "e",
        "ì": "i", "í": "i", "ị": "i", "ỉ": "i", "ĩ": "i",
        "ò": "o", "ó": "o", "ọ": "o", "ỏ": "o", "õ": "o",
        "ô": "o", "ồ": "o", "ố": "o", "ộ": "o", "ổ": "o", "ỗ": "o",
        "ơ": "o", "ờ": "o", "ớ": "o", "ợ": "o", "ở": "o", "ỡ": "o",
        "ù": "u", "ú": "u", "ụ": "u", "ủ": "u", "ũ": "u",
        "ư": "u", "ừ": "u", "ứ": "u", "ự": "u", "ử": "u", "ữ": "u",
        "ỳ": "y", "ý": "y", "ỵ": "y", "ỷ": "y", "ỹ": "y",
        "đ": "d",
    }

    for k, v in vietnamese_map.items():
        text = text.replace(k, v)

    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")

    if not text:
        text = "document"

    return text[:max_length].strip("_")


def short_hash(*parts: Any, n: int = 10) -> str:
    raw = "||".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:n]


def infer_collection_from_path(path: Union[str, Path]) -> str:
    """
    Tự suy luận collection theo đường dẫn.
    """
    path_str = str(path).lower()

    if "phap_ly" in path_str or "phap-ly" in path_str or "legal" in path_str:
        return "legal"

    if (
        "bieu_phi" in path_str
        or "bieu-phi" in path_str
        or "lai_suat" in path_str
        or "lai-suat" in path_str
        or "fee" in path_str
        or "rate" in path_str
    ):
        return "fee_rate"

    if (
        "quy_trinh" in path_str
        or "quy-trinh" in path_str
        or "san_pham" in path_str
        or "san-pham" in path_str
        or "product" in path_str
    ):
        return "product"

    return "unknown"


def make_doc_id(
    path: Union[str, Path],
    text: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    max_slug_len: int = 120,
) -> str:
    """
    Tạo doc_id ổn định.
    Ưu tiên metadata/doc_id nếu đã có.
    """
    path = Path(path)
    metadata = metadata or {}

    existing_id = metadata.get("doc_id") or metadata.get("source_doc_id")
    if existing_id:
        return str(existing_id)

    stem_slug = slugify(path.stem, max_length=max_slug_len)
    h = short_hash(str(path), text[:1000], n=8)

    return f"{stem_slug}_{h}"


# ============================================================
# LOADERS FOR FILE TYPES
# ============================================================

def load_text_file(path: Union[str, Path], collection: Optional[str] = None) -> SourceDocument:
    path = Path(path)
    text = read_text_with_fallback(path)

    collection = collection or infer_collection_from_path(path)

    metadata = {
        "source_file": path.name,
        "source_path": str(path),
        "file_ext": path.suffix.lower(),
    }

    doc_id = make_doc_id(path, text=text, metadata=metadata)

    return SourceDocument(
        doc_id=doc_id,
        text=text,
        collection=collection,
        source_path=str(path),
        source_file=path.name,
        file_ext=path.suffix.lower(),
        metadata=metadata,
    )


def load_html_file(path: Union[str, Path], collection: Optional[str] = None) -> SourceDocument:
    """
    Load HTML thành plain text sơ bộ.
    Cleaner sẽ xử lý kỹ hơn ở bước sau.
    """
    path = Path(path)
    html = read_text_with_fallback(path)

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
    except ImportError:
        text = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
        text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", "\n", text)

    collection = collection or infer_collection_from_path(path)

    metadata = {
        "source_file": path.name,
        "source_path": str(path),
        "file_ext": path.suffix.lower(),
        "loader": "html",
    }

    doc_id = make_doc_id(path, text=text, metadata=metadata)

    return SourceDocument(
        doc_id=doc_id,
        text=text,
        collection=collection,
        source_path=str(path),
        source_file=path.name,
        file_ext=path.suffix.lower(),
        metadata=metadata,
    )


def load_pdf_file(path: Union[str, Path], collection: Optional[str] = None) -> SourceDocument:
    """
    Load PDF bằng pypdf nếu đã cài.
    Nếu bạn đã OCR/convert PDF sang markdown/text rồi thì nên dùng file .md/.txt thay vì PDF.
    """
    path = Path(path)

    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError(
            "Bạn cần cài pypdf để đọc PDF: pip install pypdf. "
            "Nếu PDF đã OCR thành .txt/.md thì nên load file text thay vì PDF."
        ) from e

    reader = PdfReader(str(path))
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"\n\n[PAGE {i}]\n{page_text}")

    text = "\n".join(pages)

    collection = collection or infer_collection_from_path(path)

    metadata = {
        "source_file": path.name,
        "source_path": str(path),
        "file_ext": path.suffix.lower(),
        "num_pages": len(reader.pages),
        "loader": "pdf_pypdf",
    }

    doc_id = make_doc_id(path, text=text, metadata=metadata)

    return SourceDocument(
        doc_id=doc_id,
        text=text,
        collection=collection,
        source_path=str(path),
        source_file=path.name,
        file_ext=path.suffix.lower(),
        metadata=metadata,
    )


def load_csv_file(path: Union[str, Path], collection: Optional[str] = None) -> SourceDocument:
    """
    Load CSV/TSV thành:
    - text: mỗi dòng là một bản ghi dạng col: value | col: value
    - table_records: list record để sau này có thể tạo table_row chunks
    """
    path = Path(path)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","

    df = pd.read_csv(path, sep=sep)

    table_records = []
    text_lines = []

    for idx, row in df.iterrows():
        record = {
            str(k): None if pd.isna(v) else v
            for k, v in row.to_dict().items()
        }

        record_text = " | ".join(
            f"{k}: {v}"
            for k, v in record.items()
            if v is not None and str(v).strip() != ""
        )

        table_records.append({
            "row_index": int(idx),
            "record": record,
            "record_text": record_text,
        })

        text_lines.append(record_text)

    text = "\n".join(text_lines)

    collection = collection or infer_collection_from_path(path)

    metadata = {
        "source_file": path.name,
        "source_path": str(path),
        "file_ext": path.suffix.lower(),
        "num_rows": int(len(df)),
        "num_columns": int(len(df.columns)),
        "columns": list(map(str, df.columns)),
        "loader": "csv",
    }

    doc_id = make_doc_id(path, text=text, metadata=metadata)

    return SourceDocument(
        doc_id=doc_id,
        text=text,
        collection=collection,
        source_path=str(path),
        source_file=path.name,
        file_ext=path.suffix.lower(),
        metadata=metadata,
        table_records=table_records,
    )


def normalize_json_object_to_document(
    obj: Dict[str, Any],
    path: Union[str, Path],
    collection: Optional[str] = None,
) -> SourceDocument:
    """
    Chuyển object JSON/JSONL đã có sẵn thành SourceDocument.
    Hỗ trợ format cleaned hiện tại của bạn:
    {
      "doc_id": "...",
      "text": "...",
      "metadata": {...},
      "table_records": [...]
    }
    """
    path = Path(path)

    metadata = dict(obj.get("metadata") or {})

    text = (
        obj.get("text")
        or obj.get("content")
        or obj.get("page_content")
        or ""
    )

    table_records = obj.get("table_records") or obj.get("tables") or []

    collection = (
        collection
        or obj.get("collection")
        or metadata.get("collection")
        or infer_collection_from_path(path)
    )

    metadata.update({
        "source_file": metadata.get("source_file", path.name),
        "source_path": metadata.get("source_path", str(path)),
        "file_ext": path.suffix.lower(),
        "loader": metadata.get("loader", "json_or_jsonl"),
    })

    doc_id = obj.get("doc_id") or metadata.get("doc_id") or make_doc_id(
        path,
        text=text,
        metadata=metadata,
    )

    return SourceDocument(
        doc_id=str(doc_id),
        text=str(text),
        collection=str(collection),
        source_path=str(path),
        source_file=path.name,
        file_ext=path.suffix.lower(),
        metadata=metadata,
        table_records=table_records,
    )


def load_json_file(path: Union[str, Path], collection: Optional[str] = None) -> List[SourceDocument]:
    """
    Load JSON. Nếu JSON là list thì trả về nhiều document.
    Nếu JSON là dict thì trả về một document.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return [
            normalize_json_object_to_document(obj, path, collection=collection)
            for obj in data
            if isinstance(obj, dict)
        ]

    if isinstance(data, dict):
        return [
            normalize_json_object_to_document(data, path, collection=collection)
        ]

    text = json.dumps(data, ensure_ascii=False, indent=2)

    doc = load_text_file(path, collection=collection)
    doc.text = text
    return [doc]


def load_jsonl_file(path: Union[str, Path], collection: Optional[str] = None) -> List[SourceDocument]:
    path = Path(path)
    docs = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}, line {line_no}: {e}")

            if not isinstance(obj, dict):
                obj = {"text": str(obj), "metadata": {"line_no": line_no}}

            doc = normalize_json_object_to_document(obj, path, collection=collection)
            doc.metadata["jsonl_line_no"] = line_no
            docs.append(doc)

    return docs


# ============================================================
# PUBLIC API
# ============================================================

def load_file(path: Union[str, Path], collection: Optional[str] = None) -> List[SourceDocument]:
    """
    Load một file bất kỳ thành list SourceDocument.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()

    if ext in {".txt", ".md", ".markdown"}:
        return [load_text_file(path, collection=collection)]

    if ext in {".html", ".htm"}:
        return [load_html_file(path, collection=collection)]

    if ext == ".pdf":
        return [load_pdf_file(path, collection=collection)]

    if ext in {".csv", ".tsv"}:
        return [load_csv_file(path, collection=collection)]

    if ext == ".json":
        return load_json_file(path, collection=collection)

    if ext == ".jsonl":
        return load_jsonl_file(path, collection=collection)

    raise ValueError(f"Unsupported file extension: {ext}. File: {path}")


def iter_files(
    root_dir: Union[str, Path],
    recursive: bool = True,
    extensions: Optional[Iterable[str]] = None,
) -> Iterator[Path]:
    """
    Duyệt file trong thư mục, bỏ qua file report/metadata/intermediate.
    """
    root_dir = Path(root_dir)
    extensions = set(e.lower() for e in (extensions or SUPPORTED_EXTENSIONS))

    if not root_dir.exists():
        raise FileNotFoundError(f"Directory not found: {root_dir}")

    pattern = "**/*" if recursive else "*"

    for path in root_dir.glob(pattern):
        if not path.is_file():
            continue

        if should_skip_file(path):
            continue

        if path.suffix.lower() in extensions:
            yield path


def load_directory(
    root_dir: Union[str, Path],
    recursive: bool = True,
    collection: Optional[str] = None,
    extensions: Optional[Iterable[str]] = None,
    skip_errors: bool = True,
) -> List[SourceDocument]:
    """
    Load toàn bộ tài liệu trong một thư mục.
    """
    docs: List[SourceDocument] = []
    errors: List[Dict[str, str]] = []

    for path in iter_files(root_dir, recursive=recursive, extensions=extensions):
        try:
            file_collection = collection or infer_collection_from_path(path)
            docs.extend(load_file(path, collection=file_collection))
        except Exception as e:
            if skip_errors:
                errors.append({
                    "path": str(path),
                    "error": repr(e),
                })
                continue
            raise

    if errors:
        print(f"[load_directory] Skipped {len(errors)} files due to errors.")
        for err in errors[:10]:
            print(f"  - {err['path']}: {err['error']}")

    return docs


def load_collections(
    collection_dirs: Dict[str, Union[str, Path]],
    recursive: bool = True,
    extensions: Optional[Iterable[str]] = None,
    skip_errors: bool = True,
) -> List[SourceDocument]:
    """
    Load nhiều collection theo mapping:
    {
      "legal": "data/cleaned/Phap_ly",
      "fee_rate": "data/cleaned/Bieu_phi_Lai_suat",
      "product": "data/cleaned/Quy_trinh_San_pham"
    }
    """
    all_docs: List[SourceDocument] = []

    for collection, directory in collection_dirs.items():
        docs = load_directory(
            directory,
            recursive=recursive,
            collection=collection,
            extensions=extensions,
            skip_errors=skip_errors,
        )
        all_docs.extend(docs)
        print(f"[load_collections] Loaded {len(docs)} docs from {collection}: {directory}")

    return all_docs


def documents_to_jsonl(
    docs: Iterable[SourceDocument],
    output_path: Union[str, Path],
) -> None:
    """
    Ghi SourceDocument ra JSONL.
    """
    write_jsonl((doc.to_dict() for doc in docs), output_path)