import streamlit as st

from api_client import chat_ask


# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="CrediGuide - Chatbot RAG",
    page_icon="🤖",
    layout="wide"
)


# =========================
# HELPER FUNCTIONS
# =========================
def init_state():
    if "rag_chat_messages" not in st.session_state:
        st.session_state["rag_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là chatbot hỗ trợ tra cứu kiến thức tín dụng. "
                    "Bạn có thể hỏi về pháp lý, biểu phí, lãi suất, quy trình, sản phẩm vay "
                    "hoặc kiến thức nghiệp vụ ngân hàng."
                )
            }
        ]

def convert_history_for_api(messages):
    history = []

    for msg in messages:
        if msg["role"] in {"user", "assistant"}:
            history.append(
                {
                    "role": msg["role"],
                    "content": msg["content"]
                }
            )

    return history


def render_sources(sources):
    if not sources:
        return

    with st.expander("Nguồn tài liệu tham khảo", expanded=False):
        for i, src in enumerate(sources, start=1):
            title = src.get("title") or src.get("source") or src.get("document_title") or "Không rõ tiêu đề"
            doc_id = src.get("doc_id") or src.get("document_id") or src.get("id") or ""
            score = src.get("score") or src.get("rerank_score") or src.get("similarity") or None
            content = src.get("content") or src.get("text") or src.get("chunk") or ""

            st.markdown(f"**Nguồn {i}: {title}**")

            if doc_id:
                st.caption(f"Mã tài liệu: {doc_id}")

            if score is not None:
                try:
                    st.caption(f"Điểm liên quan: {float(score):.4f}")
                except Exception:
                    st.caption(f"Điểm liên quan: {score}")

            if content:
                st.write(content[:1000])

            st.markdown("---")


# =========================
# MAIN
# =========================
init_state()

st.title("🤖 Chatbot RAG - Tra cứu nghiệp vụ tín dụng")
st.caption(
    "Trang này dùng để hỏi đáp kiến thức chung từ kho tài liệu: pháp lý, biểu phí, "
    "lãi suất, quy trình, sản phẩm và kiến thức nghiệp vụ."
)

with st.sidebar:
    st.header("Tùy chọn")

    st.caption("Chatbot chỉ dùng RAGAgent cho câu hỏi nghiệp vụ. Hồ sơ tín dụng xử lý ở trang Credit Assessment.")

    if st.button("Xóa lịch sử chat"):
        st.session_state["rag_chat_messages"] = [
            {
                "role": "assistant",
                "content": "Đã xóa lịch sử. Bạn muốn tra cứu nội dung gì?"
            }
        ]
        st.rerun()

    st.markdown("---")
    st.markdown("### Ví dụ câu hỏi")

    examples = [
        "Điều kiện vay tín chấp cá nhân là gì?",
        "Công thức tính lãi quá hạn như thế nào?",
        "Hồ sơ vay mua nhà thường cần giấy tờ gì?",
        "Quy trình thẩm định tín dụng cá nhân gồm những bước nào?",
        "Cán bộ thẩm định cần kiểm tra những thông tin nào về thu nhập?",
    ]
    for ex in examples:
        if st.button(ex):
            st.session_state["rag_example_question"] = ex
            st.rerun()


# Render chat history
for message in st.session_state["rag_chat_messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            render_sources(message["sources"])


# Input
default_question = st.session_state.pop("rag_example_question", None)

if default_question:
    user_question = default_question
else:
    user_question = st.chat_input("Nhập câu hỏi nghiệp vụ tín dụng...")


if user_question:
    st.session_state["rag_chat_messages"].append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Đang tra cứu tài liệu và sinh câu trả lời..."):
            try:
                response = chat_ask(
                    question=user_question,
                    chat_history=convert_history_for_api(
                        st.session_state["rag_chat_messages"][:-1]
                    ),
                )

                answer = response.get("answer", "Không nhận được câu trả lời từ hệ thống.")
                sources = response.get("sources", [])
                route = response.get("route", "rag_agent")

                st.markdown(answer)
                st.caption(f"Route: {route}")

                render_sources(sources)

                st.session_state["rag_chat_messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "route": route
                    }
                )

            except Exception as e:
                error_message = f"Lỗi khi gọi chatbot API: {e}"
                st.error(error_message)

                st.session_state["rag_chat_messages"].append(
                    {
                        "role": "assistant",
                        "content": error_message
                    }
                )
