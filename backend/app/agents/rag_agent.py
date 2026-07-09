# src/agents/rag_agent.py

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

from app.tools.retrieval_tools import RetrievalTools

from app.tools.retrieval_tools import (
    retrieve_context_tool,
)


# ============================================================
# PROJECT ROOT / ENV
# ============================================================

def _find_project_root() -> Path:
    start = Path(__file__).resolve().parent

    for parent in (start, *start.parents):
        if (parent / ".env").exists():
            return parent

    return Path.cwd()


PROJECT_ROOT = _find_project_root()
ENV_PATH = PROJECT_ROOT / ".env"

if load_dotenv is not None:
    load_dotenv(dotenv_path=ENV_PATH, override=False)


# ============================================================
# STRICT ENV HELPERS
# ============================================================

def _env_required_str(name: str) -> str:
    value = os.getenv(name)

    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required env variable: {name}")

    return str(value).strip()


def _env_required_int(name: str) -> int:
    raw = _env_required_str(name)

    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid int env variable {name}={raw!r}") from exc


def _env_required_bool(name: str) -> bool:
    raw = _env_required_str(name).lower()

    if raw in {"true", "yes", "y", "on"}:
        return True

    if raw in {"false", "no", "n", "off"}:
        return False

    raise ValueError(
        f"Invalid bool env variable. Use true/false, yes/no, y/n, on/off."
    )


def _get_value(value: Optional[Any], env_name: str, value_type: str = "str") -> Any:
    """
    Ưu tiên giá trị được service_factory truyền vào.
    Nếu None thì đọc từ .env.
    """
    if value is not None:
        return value

    if value_type == "int":
        return _env_required_int(env_name)

    if value_type == "bool":
        return _env_required_bool(env_name)

    return _env_required_str(env_name)


# ============================================================
# CONFIG
# ============================================================

@dataclass
class RAGAgentConfig:
    """
    Cấu hình RAG Agent.

    Các field để Optional nhằm tránh hardcode default trong code.
    Nếu service_factory không truyền vào, __post_init__ sẽ đọc từ .env.
    """
    default_top_k: Optional[int] = None
    use_llm: Optional[bool] = None
    include_sources: Optional[bool] = None
    include_context: Optional[bool] = None

    # Legacy no-op fields kept so older constructors do not break.
    default_search_collection: Optional[str] = None
    fallback_collection: Optional[str] = None

    prompt_version: Optional[str] = None
    debug_prompt: Optional[bool] = None
    debug_context_checks: Optional[bool] = None

    rule_top_n: Optional[int] = None
    rule_snippet_chars: Optional[int] = None

    def __post_init__(self) -> None:
        self.default_top_k = _get_value(
            self.default_top_k,
            "DEFAULT_TOP_K",
            "int",
        )

        self.use_llm = _get_value(
            self.use_llm,
            "RAG_USE_LLM",
            "bool",
        )

        self.include_sources = _get_value(
            self.include_sources,
            "RAG_INCLUDE_SOURCES",
            "bool",
        )

        self.include_context = _get_value(
            self.include_context,
            "RAG_INCLUDE_CONTEXT",
            "bool",
        )

        self.prompt_version = _get_value(
            self.prompt_version,
            "RAG_PROMPT_VERSION",
            "str",
        )

        self.debug_prompt = _get_value(
            self.debug_prompt,
            "RAG_DEBUG_PROMPT",
            "bool",
        )

        self.debug_context_checks = _get_value(
            self.debug_context_checks,
            "RAG_DEBUG_CONTEXT_CHECKS",
            "bool",
        )

        self.rule_top_n = _get_value(
            self.rule_top_n,
            "RAG_RULE_TOP_N",
            "int",
        )

        self.rule_snippet_chars = _get_value(
            self.rule_snippet_chars,
            "RAG_RULE_SNIPPET_CHARS",
            "int",
        )


# ============================================================
# TEXT HELPERS
# ============================================================

def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def compact_spaces(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def trim_text(text: Any, max_chars: int) -> str:
    text = compact_spaces(text)

    if len(text) <= max_chars:
        return text

    cut = text[:max_chars]

    last_stop = max(
        cut.rfind("."),
        cut.rfind(";"),
        cut.rfind(":"),
        cut.rfind("!"),
        cut.rfind("?"),
        cut.rfind("\n"),
    )

    if last_stop > 0:
        cut = cut[: last_stop + 1]

    return cut.rstrip() + "..."


def get_result_text(result: Dict[str, Any]) -> str:
    return str(
        result.get("text")
        or result.get("content")
        or result.get("document")
        or result.get("text_preview")
        or ""
    )


def strip_source_markers_from_context(context: str) -> str:
    context = normalize_text(context)

    if not context:
        return ""

    context = re.sub(r"^\s*\[S\d+\]\s*", "", context, flags=re.MULTILINE)
    context = re.sub(r"\[S\d+\]", "", context)

    context = context.replace("collection=", "Loại tài liệu: ")
    context = context.replace("doc_id=", "Mã tài liệu: ")
    context = context.replace("chunk_type=", "Loại đoạn: ")
    context = context.replace("heading=", "Tiêu đề: ")

    return normalize_text(context)


def clean_answer_source_markers(answer: Any) -> str:
    text = normalize_text(answer)

    if not text:
        return ""

    patterns = [
        r"\s*Căn cứ(?:\s+nguồn)?\s*:?\s*\[S\d+\]\s*\.?\s*$",
        r"\s*Dựa\s+vào\s*\[S\d+\]\s*\.?\s*$",
        r"\s*Dựa\s+theo\s*\[S\d+\]\s*\.?\s*$",
        r"\s*Nguồn\s*:?\s*\[S\d+\]\s*\.?\s*$",
        r"\s*Theo\s*\[S\d+\]\s*\.?\s*$",
        r"\s*\(?(?:Căn cứ|Dựa vào|Theo)\s*\[S\d+\]\)?\s*\.?\s*$",
    ]

    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    text = re.sub(r"\s*\[S\d+\]\s*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text


def has_real_5_percent(text: str) -> bool:
    lower = normalize_text(text).lower()

    return bool(
        re.search(r"(?<!\d)5\s*%", lower)
        or re.search(r"không\s+quá\s+5\s*%", lower)
        or "năm phần trăm" in lower
    )


def has_30_percent(text: str) -> bool:
    lower = normalize_text(text).lower()

    return bool(
        re.search(r"(?<!\d)30\s*%", lower)
        or re.search(r"không\s+quá\s+30\s*%", lower)
        or "ba mươi phần trăm" in lower
    )


# ============================================================
# SOURCE HELPERS
# ============================================================

def build_source_lines(sources: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []

    for idx, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            continue

        collection = source.get("collection", "")
        doc_id = source.get("doc_id", "")
        heading = source.get("parent_heading") or source.get("heading") or ""

        lines.append(
            f"Nguồn {idx}: loại_tài_liệu={collection}; "
            f"mã_tài_liệu={doc_id}; tiêu_đề={heading}"
        )

    return lines


# ============================================================
# RULE-BASED FALLBACK ANSWER
# ============================================================

def build_general_rag_answer(results: List[Dict[str, Any]], config: RAGAgentConfig) -> str:
    if not results:
        return "Không tìm thấy thông tin phù hợp trong kho tri thức."

    lines: List[str] = []
    lines.append("Tôi tìm thấy các thông tin liên quan sau:")

    for result in results[: config.rule_top_n]:
        heading = result.get("parent_heading") or result.get("heading") or ""
        text = normalize_text(get_result_text(result))

        lines.append(f"\n- {heading}")
        lines.append(trim_text(text, max_chars=config.rule_snippet_chars))

    return "\n".join(lines)


# ============================================================
# LLM PROMPT
# ============================================================

def build_llm_prompt(
    query: str,
    context: str,
    sources: List[Dict[str, Any]],
    config: RAGAgentConfig,
) -> str:
    """
    Prompt chuẩn hóa cho LLM trong RAG.

    Mục tiêu:
    - LLM phải đọc toàn bộ các chunk trong CONTEXT, không chỉ chunk đầu tiên.
    - Chunk nào có thông tin liên quan thì phải được xem xét.
    - Nếu câu hỏi hỏi "bao nhiêu", LLM phải đọc cả cụm điều kiện đi kèm số liệu,
      không được chỉ nhìn vào con số.
    - Nếu nhiều chunk cùng có thông tin, phải đưa ra đầy đủ nhưng phân biệt:
      đáp án trực tiếp và thông tin liên quan.
    """
    clean_context = strip_source_markers_from_context(context)
    source_info = build_source_lines(sources)

    if config.debug_context_checks:
        print("HAS_REAL_5_PERCENT_IN_CLEAN_CONTEXT:", has_real_5_percent(clean_context))
        print("HAS_30_PERCENT_IN_CLEAN_CONTEXT:", has_30_percent(clean_context))
        print(clean_context)

    return f"""
PROMPT_VERSION: {config.prompt_version}
Bạn là trợ lý tra cứu nội bộ ngân hàng, hỗ trợ cán bộ thẩm định tín dụng.

NHIỆM VỤ:
Trả lời CÂU HỎI bằng cách đọc và đối chiếu TOÀN BỘ CONTEXT được cung cấp.
CONTEXT có thể gồm nhiều chunk khác nhau. Mỗi chunk có thể chứa một phần thông tin đúng, thông tin liên quan, hoặc thông tin dễ gây nhầm lẫn.
Bạn không được chỉ dựa vào chunk đầu tiên hoặc chunk có vẻ phù hợp nhất. Bạn phải rà soát tất cả các chunk trong CONTEXT trước khi trả lời.

NGUYÊN TẮC SỬ DỤNG CONTEXT:

1. Chỉ sử dụng thông tin có trong CONTEXT. Không dùng kiến thức bên ngoài.
2. Phải đọc toàn bộ CONTEXT, không được chỉ lấy thông tin từ chunk đầu tiên.
3. Nếu nhiều chunk cùng chứa thông tin liên quan đến câu hỏi, phải tổng hợp đầy đủ các thông tin đó.
4. Nếu một chunk chứa đáp án trực tiếp, còn chunk khác chứa thông tin gần giống nhưng thuộc điều kiện khác, phải:

   * đưa đáp án trực tiếp lên trước;
   * đưa thông tin điều kiện khác vào phần "Thông tin liên quan";
   * ghi rõ điều kiện để tránh nhầm lẫn.
5. Nếu CONTEXT không có bất kỳ thông tin trực tiếp nào để trả lời, chỉ khi đó mới trả lời:
   "Chưa đủ dữ liệu để trả lời chính xác."
6. Không được trả lời "Chưa đủ dữ liệu" nếu trong CONTEXT có ít nhất một chunk chứa thông tin trực tiếp hoặc gần trực tiếp cho câu hỏi.

QUY TẮC BẮT BUỘC KHI CÂU HỎI HỎI "BAO NHIÊU", "MỨC NÀO", "TỶ LỆ", "PHÍ", "LÃI SUẤT", "THỜI HẠN", "CÔNG THỨC":

1. Không được chỉ nhìn vào con số. Phải đọc cả cụm từ, câu hoặc dòng chứa con số đó.
2. Số liệu trả lời chính phải đi cùng đúng điều kiện được hỏi.
3. Nếu trong CONTEXT có nhiều số liệu, phải xác định từng số liệu thuộc điều kiện nào.
4. Không được lấy số liệu từ điều kiện khác làm đáp án chính.
5. Khi trả lời, phải nêu cả số liệu và điều kiện đi kèm số liệu.
6. Nếu cùng một câu hỏi có nhiều mức áp dụng theo từng nhóm khách hàng, địa bàn, thời hạn hoặc sản phẩm, phải liệt kê các mức có liên quan thay vì chỉ chọn một mức.

VÍ DỤ PHÂN BIỆT ĐIỀU KIỆN:

* Nếu hỏi "cùng địa bàn" thì không được lấy mức của "khác địa bàn" làm đáp án chính.
* Nếu hỏi "khác địa bàn" thì không được lấy mức của "cùng địa bàn" làm đáp án chính.
* Nếu hỏi "đặt cọc" thì không được lấy mức "thanh toán lần đầu" làm đáp án chính.
* Nếu hỏi "thanh toán lần đầu" thì không được lấy mức "đặt cọc" làm đáp án chính.
* Nếu hỏi "khách hàng thông thường" thì không được lấy mức của Premier hoặc Private làm đáp án chính.
* Nếu hỏi "Private" thì không được lấy mức của khách hàng thông thường làm đáp án chính.
* Nếu hỏi "năm đầu tiên" thì không được lấy mức từ năm thứ hai trở đi làm đáp án chính.
* Nếu hỏi "dư nợ gốc quá hạn" thì không được nhầm với "chậm trả lãi".

QUY TẮC RIÊNG CHO BẢNG PHÍ, LÃI SUẤT:

1. Mỗi dòng bảng là một điều kiện riêng.
2. Phải chọn dòng có điều kiện khớp nhất với câu hỏi.
3. Nếu các dòng gần nhau có điều kiện khác nhau, phải đọc tên dòng và cột tương ứng trước khi lấy giá trị.
4. Nếu có nhiều dòng cùng liên quan, phải trình bày:

   * dòng khớp trực tiếp;
   * các dòng liên quan khác để đối chiếu.
5. Không được lấy giá trị ở dòng kế bên nếu dòng đó thuộc điều kiện khác.

QUY TẮC RIÊNG CHO VĂN BẢN PHÁP LÝ:

1. Phải ưu tiên điều, khoản, điểm có nội dung khớp trực tiếp với câu hỏi.
2. Nếu nhiều điều cùng nói về một chủ đề, phải phân biệt rõ phạm vi của từng điều.
3. Nếu một điều quy định mức chính, điều khác quy định mức liên quan, phải nêu rõ điều nào là đáp án chính.
4. Không được lấy tỷ lệ ở điều khác nếu điều đó nói về một nghiệp vụ khác.

QUY TẮC NGUỒN:

1. Không chèn nguồn trực tiếp trong thân câu trả lời.
2. Không viết nguồn theo dạng inline như:

   * ([Nguồn 1])
   * ([Nguồn 2: ...])
   * [Nguồn 3]
   * Dựa vào [S1]
   * Căn cứ [S2]
3. Nội dung trả lời chính phải sạch, dễ đọc, không bị ngắt bởi ký hiệu nguồn.
4. Tất cả nguồn tham khảo phải được đưa xuống cuối câu trả lời trong mục riêng tên là "Nguồn tham khảo".
5. Dòng "Nguồn tham khảo:" phải đứng riêng một dòng.
6. Sau dòng "Nguồn tham khảo:" bắt buộc phải xuống dòng.
7. Mỗi nguồn tham khảo phải bắt đầu bằng dấu gạch đầu dòng "-".
8. Mỗi nguồn tham khảo phải nằm trên một dòng riêng.
9. Không được gộp nhiều nguồn trong cùng một dòng.
10. Không được viết nguồn ngay sau dấu hai chấm của tiêu đề "Nguồn tham khảo:".
11. Không hiển thị mã nguồn kỹ thuật như [S1], [S2], [S3].
12. Nguồn phải được viết bằng tên dễ hiểu cho người dùng, ví dụ:

* "Điều 23, Luật Kinh doanh bất động sản 2023";
* "Biểu phí BIDV, mục rút tiền mặt cùng địa bàn";
* "Tài liệu PGBank, mục lãi suất chậm trả lãi";
* "Tài liệu BAOVIET Bank, điều kiện vay EZ-Saving".

13. Nếu không xác định được tên nguồn đẹp, dùng metadata trong THÔNG TIN NGUỒN để tạo tên nguồn dễ hiểu.
14. Mỗi nguồn trong mục "Nguồn tham khảo" phải ghi ngắn gọn nguồn đó hỗ trợ cho thông tin nào.
15. Không đưa nguồn không liên quan đến câu trả lời.

QUY TẮC TRẢ LỜI:

1. Trả lời bằng tiếng Việt.
2. Luôn bắt đầu bằng lời chào lịch sự, ví dụ: "Chào bạn," hoặc "Chào anh/chị,".
3. Đưa đáp án trực tiếp ở đầu câu trả lời.
4. Sau đó, nếu các chunk khác có thông tin liên quan, thêm phần "Thông tin liên quan".
5. Nếu có nguy cơ nhầm điều kiện, thêm phần "Lưu ý".
6. Cuối câu trả lời luôn có phần "Nguồn tham khảo" nếu CONTEXT có thông tin nguồn.
7. Không liệt kê toàn bộ CONTEXT, chỉ lấy các thông tin liên quan.
8. Không dùng các cụm mơ hồ như "thường", "có thể", "tùy trường hợp", "nhiều khả năng" nếu CONTEXT không nêu rõ.
9. Không nhắc lại rằng bạn là AI.
10. Không viết các cụm như "Dựa vào [S1]", "Căn cứ [S1]", "Nguồn: [S1]".
11. Không đặt nguồn trong ngoặc ngay sau câu trả lời.

ĐỊNH DẠNG TRẢ LỜI BẮT BUỘC:
Chào anh/chị,

[Đáp án trực tiếp. Nếu có số liệu, phí, lãi suất, tỷ lệ, thời hạn hoặc công thức thì phải nêu kèm đúng điều kiện áp dụng.]

Thông tin liên quan:
[Nếu có thông tin gần liên quan từ chunk khác, trình bày tại đây. Nếu không có thì bỏ mục này.]

Lưu ý:
[Chỉ ghi nếu cần phân biệt điều kiện để tránh nhầm lẫn. Nếu không cần thì bỏ mục này.]

Nguồn tham khảo:

* [Tên nguồn dễ hiểu 1]: [thông tin chính mà nguồn này hỗ trợ].
* [Tên nguồn dễ hiểu 2]: [thông tin chính mà nguồn này hỗ trợ].
* [Tên nguồn dễ hiểu 3]: [thông tin chính mà nguồn này hỗ trợ].

YÊU CẦU ĐẶC BIỆT VỀ FORMAT NGUỒN:

* Không được viết: "Nguồn tham khảo: [Tên nguồn 1]... [Tên nguồn 2]..."
* Phải viết đúng dạng:
  Nguồn tham khảo:

  * [Tên nguồn 1]: [nội dung hỗ trợ].
  * [Tên nguồn 2]: [nội dung hỗ trợ].
* Nếu có từ 2 nguồn trở lên, bắt buộc mỗi nguồn nằm ở một dòng riêng.
* Nếu chỉ có 1 nguồn, nguồn đó vẫn phải bắt đầu bằng dấu "-".
* Không dùng dấu ngoặc vuông cho mã kỹ thuật nguồn như [S1], [S2].

THÔNG TIN NGUỒN:
{source_info}

CÂU HỎI:
{query}

CONTEXT:
{clean_context}

ĐÁP ÁN:
""".strip()


# ============================================================
# RAG AGENT
# ============================================================

class RAGAgent:
    """
    Agent tra cứu tri thức ngân hàng.

    Có thể hoạt động theo 2 chế độ:
    - Rule-based answer builder: không cần LLM.
    - LLM answer generation: truyền llm_generate(prompt) vào.
    """

    def __init__(
        self,
        config: Optional[RAGAgentConfig] = None,
        llm_generate: Optional[Callable[[str], str]] = None,
        retrieval_tools: Optional[RetrievalTools] = None,
    ):
        self.config = config or RAGAgentConfig()
        self.llm_generate = llm_generate
        self.retrieval_tools = retrieval_tools

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        effective_top_k = top_k if top_k is not None else self.config.default_top_k

        if self.retrieval_tools is not None:
            return self.retrieval_tools.search_banking_knowledge(
                query=query,
                top_k=effective_top_k,
            )

        return retrieve_context_tool(
            query=query,
            collection="all",
            top_k=effective_top_k,
        )

    def generate_answer(
        self,
        query: str,
        retrieval_output: Dict[str, Any],
    ) -> str:
        results = retrieval_output.get("results") or []

        context = retrieval_output.get("context", "")
        sources = retrieval_output.get("sources", [])

        if self.config.use_llm and self.llm_generate is not None:
            prompt = build_llm_prompt(
                query=query,
                context=context,
                sources=sources,
                config=self.config,
            )

            if self.config.debug_prompt:
                print("\n" + "=" * 80)
                print(f"PROMPT_VERSION: {self.config.prompt_version}")
                print(prompt)
                print("=" * 80 + "\n")

            answer = self.llm_generate(prompt)
            return clean_answer_source_markers(answer)

        return build_general_rag_answer(results, self.config)

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        retrieval_output = self.retrieve(
            query=query,
            top_k=top_k,
        )

        answer = self.generate_answer(
            query=query,
            retrieval_output=retrieval_output,
        )

        answer = clean_answer_source_markers(answer)

        response = {
            "agent": "rag_agent",
            "status": retrieval_output.get("status", "success"),
            "query": query,
            "resolved_collection": retrieval_output.get("resolved_collection"),
            "answer": answer,
            "sources": retrieval_output.get("sources", []),
            "num_results": retrieval_output.get("num_results", 0),
        }

        if self.config.include_sources:
            response["results"] = retrieval_output.get("results", [])

        if self.config.include_context:
            response["context"] = retrieval_output.get("context", "")

        return response


# ============================================================
# SINGLETON HELPERS
# ============================================================

_DEFAULT_RAG_AGENT: Optional[RAGAgent] = None


def get_rag_agent(
    config: Optional[RAGAgentConfig] = None,
    llm_generate: Optional[Callable[[str], str]] = None,
    force_reload: bool = False,
) -> RAGAgent:
    global _DEFAULT_RAG_AGENT

    if _DEFAULT_RAG_AGENT is None or force_reload:
        _DEFAULT_RAG_AGENT = RAGAgent(
            config=config,
            llm_generate=llm_generate,
        )

    return _DEFAULT_RAG_AGENT


def rag_agent_run(
    user_query: str,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    return get_rag_agent().run(
        user_query=user_query,
        top_k=top_k,
    )
