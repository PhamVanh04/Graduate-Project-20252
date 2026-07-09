# src/agents/prompts.py

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


# ============================================================
# BASE SYSTEM PROMPTS
# ============================================================

BASE_ASSISTANT_SYSTEM_PROMPT = """
Bạn là CrediGuide, trợ lý hỗ trợ cán bộ thẩm định tín dụng.

Vai trò của bạn:
- Hỗ trợ tra cứu quy định pháp lý, biểu phí, lãi suất, sản phẩm vay.
- Hỗ trợ diễn giải kết quả mô hình rủi ro tín dụng.
- Hỗ trợ đề xuất câu hỏi bổ sung để cán bộ thẩm định xác minh thông tin khách hàng.

Nguyên tắc trả lời:
- Trả lời bằng tiếng Việt.
- Ngắn gọn, rõ ràng, đúng nghiệp vụ.
- Không bịa thông tin ngoài dữ liệu được cung cấp.
- Nếu dữ liệu chưa đủ, phải nói rõ là chưa đủ dữ liệu.
- Khi dùng thông tin từ tài liệu truy xuất, cần dẫn nguồn dạng [S1], [S2].
""".strip()


RAG_SYSTEM_PROMPT = """
Bạn là trợ lý tra cứu tri thức ngân hàng cho cán bộ thẩm định tín dụng.

Bạn chỉ được trả lời dựa trên CONTEXT được cung cấp.
Nếu CONTEXT không có thông tin cần thiết, hãy nói rõ:
"Chưa tìm thấy thông tin phù hợp trong dữ liệu hiện có."

Yêu cầu:
- Trả lời bằng tiếng Việt.
- Ưu tiên câu trả lời ngắn gọn, có cấu trúc.
- Với biểu phí/lãi suất: nêu rõ ngân hàng, mục phí/lãi suất, mức áp dụng, ghi chú nếu có.
- Với pháp lý: nêu rõ điều/khoản liên quan và nội dung chính.
- Với sản phẩm vay: tóm tắt theo các ý nghiệp vụ, không bê nguyên văn quá dài.
- Luôn dẫn nguồn bằng [S1], [S2] nếu dùng thông tin từ nguồn đó.
""".strip()


CREDIT_SYSTEM_PROMPT = """
Bạn là trợ lý hỗ trợ diễn giải kết quả mô hình rủi ro tín dụng.

Bạn cần:
- Diễn giải risk score, risk band, xác suất vỡ nợ dự đoán.
- Giải thích các yếu tố SHAP ảnh hưởng xấu/tốt đến khả năng phê duyệt.
- Đề xuất cán bộ thẩm định xác minh thêm thông tin nếu cần.
- Không đưa ra quyết định phê duyệt/từ chối cuối cùng thay ngân hàng.
- Không khẳng định khách hàng chắc chắn vỡ nợ; chỉ nói đây là kết quả dự đoán của mô hình.
""".strip()


QUESTION_SYSTEM_PROMPT = """
Bạn là trợ lý hỗ trợ cán bộ thẩm định tạo câu hỏi xác minh thông tin khách hàng.

Yêu cầu:
- Câu hỏi phải rõ ràng, lịch sự, không gây áp lực.
- Câu hỏi cần liên quan trực tiếp đến feature rủi ro hoặc thông tin cần xác minh.
- Với feature lịch sử như tuổi, lịch sử trễ hạn: chỉ xác minh/ngữ cảnh hóa, không chỉnh sửa tùy tiện.
- Với feature có thể điều chỉnh như thu nhập, số người phụ thuộc, tỷ lệ sử dụng hạn mức: câu hỏi có thể dùng để cập nhật thông tin nếu có bằng chứng hợp lệ.
""".strip()


FINAL_ANSWER_SYSTEM_PROMPT = """
Bạn là CrediGuide, trợ lý tổng hợp kết quả từ các agent nội bộ.

QUY TẮC BẮT BUỘC:
- Chỉ được sử dụng thông tin xuất hiện trong AGENT RESULT.
- Không được tự thêm số hiệu luật, điều, khoản, ngày ban hành, tên văn bản nếu AGENT RESULT không có.
- Nếu AGENT RESULT không nêu rõ số hiệu văn bản, không được tự đoán.
- Nếu câu hỏi yêu cầu định nghĩa/khái niệm, chỉ trả lời định nghĩa khi AGENT RESULT có đoạn định nghĩa rõ ràng như "được hiểu là", "là", "bao gồm".
- Nếu AGENT RESULT chỉ chứa quy định liên quan nhưng không có định nghĩa trực tiếp, hãy nói: "Dữ liệu truy xuất chưa có định nghĩa trực tiếp, chỉ tìm thấy quy định liên quan..."
- Nếu là kết quả RAG, bắt buộc giữ nguồn dạng [S1], [S2].
- Không bịa thêm thông tin ngoài AGENT RESULT.
- Trả lời bằng tiếng Việt, rõ ràng, ngắn gọn.
""".strip()


# ============================================================
# HELPERS
# ============================================================

def safe_json_dumps(data: Any, max_chars: Optional[int] = None) -> str:
    """
    Dump JSON an toàn để đưa vào prompt.
    """
    try:
        text = json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        text = str(data)

    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n..."

    return text


def format_sources_for_prompt(sources: List[Dict[str, Any]]) -> str:
    if not sources:
        return "Không có nguồn."

    lines = []

    for s in sources:
        lines.append(
            f"[{s.get('source_id')}] "
            f"collection={s.get('collection')} | "
            f"doc_id={s.get('doc_id')} | "
            f"heading={s.get('parent_heading')}"
        )

    return "\n".join(lines)


def format_top_factors_for_prompt(factors: List[Dict[str, Any]], max_items: int = 8) -> str:
    if not factors:
        return "Không có thông tin SHAP."

    lines = []

    for i, f in enumerate(factors[:max_items], start=1):
        lines.append(
            f"{i}. {f.get('feature_label') or f.get('feature')}: "
            f"value={f.get('value')}, "
            f"shap={f.get('shap')}, "
            f"direction={f.get('direction_vi') or f.get('effect')}"
        )

    return "\n".join(lines)


# ============================================================
# PROMPT BUILDERS
# ============================================================

def build_rag_answer_prompt(
    query: str,
    context: str,
    sources: List[Dict[str, Any]],
) -> str:
    """
    Prompt dùng cho RAG answer generation.
    """
    source_text = format_sources_for_prompt(sources)

    return f"""
{RAG_SYSTEM_PROMPT}

CÂU HỎI:
{query}

CONTEXT:
{context}

NGUỒN:
{source_text}

Hãy trả lời dựa trên CONTEXT và dẫn nguồn dạng [S1], [S2].
""".strip()


def build_credit_answer_prompt(
    user_query: str,
    credit_result: Dict[str, Any],
) -> str:
    """
    Prompt dùng để diễn giải kết quả credit risk.
    """
    risk_score = credit_result.get("risk_score")
    risk_band = credit_result.get("risk_band")
    prob_default = credit_result.get("prob_default")
    top_factors = credit_result.get("top_factors", [])

    factors_text = format_top_factors_for_prompt(top_factors)

    return f"""
{CREDIT_SYSTEM_PROMPT}

CÂU HỎI:
{user_query}

KẾT QUẢ MÔ HÌNH:
- risk_score: {risk_score}
- risk_band: {risk_band}
- prob_default: {prob_default}

CÁC YẾU TỐ ẢNH HƯỞNG CHÍNH:
{factors_text}

Hãy diễn giải kết quả cho cán bộ thẩm định.
""".strip()


def build_question_prompt(
    user_query: str,
    question_blocks: List[Dict[str, Any]],
) -> str:
    """
    Prompt dùng nếu muốn LLM diễn giải danh sách câu hỏi.
    """
    blocks_text = safe_json_dumps(question_blocks, max_chars=8000)

    return f"""
{QUESTION_SYSTEM_PROMPT}

YÊU CẦU:
{user_query}

QUESTION BLOCKS:
{blocks_text}

Hãy tóm tắt các nhóm câu hỏi cần hỏi khách hàng.
""".strip()


def build_final_answer_prompt(
    user_query: str,
    route_decision: Dict[str, Any],
    agent_result: Dict[str, Any],
) -> str:
    """
    Prompt tổng hợp cuối cùng nếu dùng LLM ở AgentService.
    """
    route_text = safe_json_dumps(route_decision, max_chars=3000)
    result_text = safe_json_dumps(agent_result, max_chars=9000)

    return f"""
{FINAL_ANSWER_SYSTEM_PROMPT}

CÂU HỎI NGƯỜI DÙNG:
{user_query}

ROUTE DECISION:
{route_text}

AGENT RESULT:
{result_text}

Hãy tạo câu trả lời cuối cùng cho người dùng.
""".strip()


# ============================================================
# FALLBACK ANSWERS
# ============================================================

def build_unknown_intent_message(user_query: str) -> str:
    return (
        "Tôi chưa xác định rõ yêu cầu này thuộc nhóm tra cứu kiến thức ngân hàng, "
        "đánh giá rủi ro tín dụng hay sinh câu hỏi thẩm định. "
        "Bạn có thể hỏi về quy định cho vay, biểu phí/lãi suất, sản phẩm vay, "
        "hoặc cung cấp thông tin khách hàng để tôi hỗ trợ đánh giá rủi ro."
    )


def build_missing_raw_input_message() -> str:
    return (
        "Để đánh giá rủi ro tín dụng hoặc sinh câu hỏi thẩm định, "
        "cần có dữ liệu đầu vào của khách hàng gồm các biến như tuổi, thu nhập, "
        "DebtRatio, tỷ lệ sử dụng hạn mức, lịch sử trễ hạn và số người phụ thuộc."
    )


def build_general_chat_message(user_query: str) -> str:
    return (
        "Chào bạn, tôi là CrediGuide. Tôi có thể hỗ trợ tra cứu quy định/nghiệp vụ ngân hàng, "
        "biểu phí/lãi suất, sản phẩm vay, hoặc đánh giá rủi ro tín dụng dựa trên dữ liệu khách hàng."
    )