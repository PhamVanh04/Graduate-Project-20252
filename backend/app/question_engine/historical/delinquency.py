# historical/delinquency.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(feature: str, value: Any) -> List[Dict[str, Any]]:
    """
    Câu hỏi giải thích lịch sử trễ hạn (delinquency)
    KHÔNG dùng để update feature
    """

    return [

        # 1. Xác minh dữ liệu
        {
            "id": "verify_delinquency",
            "type": "mcq",
            "question": f"Số lần trễ hạn liên quan đến {feature} có chính xác không?",
            "options": [
                {"label": "Chính xác"},
                {"label": "Có thể thấp hơn thực tế"},
                {"label": "Có thể cao hơn thực tế"},
            ],
        },

        # 2. Nguyên nhân chính
        {
            "id": "reason",
            "type": "text",
            "question": "Nguyên nhân chính dẫn đến các lần trễ hạn là gì?",
        },

        # 3. Tính chất sự kiện
        {
            "id": "event_type",
            "type": "mcq",
            "question": "Các lần trễ hạn xảy ra do tình huống nào?",
            "options": [
                {"label": "Sự kiện bất khả kháng (bệnh, mất việc)"},
                {"label": "Quản lý tài chính chưa tốt"},
                {"label": "Do quên / lỗi kỹ thuật"},
            ],
        },

        # 4. Tính lặp lại
        {
            "id": "repeat",
            "type": "mcq",
            "question": "Các lần trễ hạn có xảy ra thường xuyên không?",
            "options": [
                {"label": "Chỉ 1 lần"},
                {"label": "Vài lần"},
                {"label": "Nhiều lần"},
            ],
        },

        # 5. Thời gian xảy ra
        {
            "id": "time",
            "type": "mcq",
            "question": "Các lần trễ hạn chủ yếu xảy ra khi nào?",
            "options": [
                {"label": "Hơn 2 năm trước"},
                {"label": "Trong 1–2 năm gần đây"},
                {"label": "Trong 6 tháng gần đây"},
            ],
        },

        # 6. Đã khắc phục chưa
        {
            "id": "resolved",
            "type": "mcq",
            "question": "Hiện tại các khoản trễ hạn đã được xử lý chưa?",
            "options": [
                {"label": "Đã xử lý hoàn toàn"},
                {"label": "Đang xử lý"},
                {"label": "Chưa xử lý"},
            ],
        },

        # 7. Tình trạng hiện tại
        {
            "id": "current_status",
            "type": "mcq",
            "question": "Tình trạng trả nợ hiện tại của anh/chị như thế nào?",
            "options": [
                {"label": "Luôn đúng hạn"},
                {"label": "Đôi khi trễ"},
                {"label": "Thường xuyên trễ"},
            ],
        },

        # 8. Biện pháp cải thiện
        {
            "id": "improvement",
            "type": "text",
            "question": "Anh/chị đã làm gì để cải thiện tình trạng trả nợ?",
        },

        # 9. Công cụ hỗ trợ
        {
            "id": "tool",
            "type": "mcq",
            "question": "Anh/chị có sử dụng công cụ nhắc nhở thanh toán không?",
            "options": [
                {"label": "Không"},
                {"label": "Có (app / sms)"},
                {"label": "Có (auto debit)"},
            ],
        },

        # 10. Khả năng tái diễn
        {
            "id": "future_risk",
            "type": "mcq",
            "question": "Khả năng xảy ra trễ hạn trong tương lai?",
            "options": [
                {"label": "Rất thấp"},
                {"label": "Trung bình"},
                {"label": "Cao"},
            ],
        },
    ]


# =========================
# APPLY (NO CHANGE)
# =========================
def apply(value, answers):
    """
    Historical feature → KHÔNG update
    """
    return value