# historical/age.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(feature: str, value: Any) -> List[Dict[str, Any]]:
    """
    Câu hỏi xác minh & contextualize độ tuổi
    """

    return [

        # 1. Xác minh
        {
            "id": "verify_age",
            "type": "mcq",
            "question": "Thông tin độ tuổi có chính xác không?",
            "options": [
                {"label": "Chính xác"},
                {"label": "Có sai lệch nhẹ"},
                {"label": "Sai đáng kể"},
            ],
        },

        # 2. Giai đoạn cuộc sống
        {
            "id": "life_stage",
            "type": "mcq",
            "question": "Anh/chị đang ở giai đoạn nào?",
            "options": [
                {"label": "Mới đi làm"},
                {"label": "Ổn định sự nghiệp"},
                {"label": "Gần nghỉ hưu"},
            ],
        },

        # 3. Ổn định công việc
        {
            "id": "career_stability",
            "type": "mcq",
            "question": "Công việc hiện tại có ổn định không?",
            "options": [
                {"label": "Không ổn định"},
                {"label": "Tương đối ổn định"},
                {"label": "Rất ổn định"},
            ],
        },

        # 4. Thu nhập theo độ tuổi
        {
            "id": "income_trend_age",
            "type": "mcq",
            "question": "Thu nhập của anh/chị theo thời gian?",
            "options": [
                {"label": "Đang tăng"},
                {"label": "Ổn định"},
                {"label": "Giảm"},
            ],
        },

        # 5. Nghĩa vụ tài chính
        {
            "id": "financial_burden_age",
            "type": "mcq",
            "question": "Nghĩa vụ tài chính hiện tại?",
            "options": [
                {"label": "Thấp"},
                {"label": "Trung bình"},
                {"label": "Cao"},
            ],
        },

        # 6. Kế hoạch tương lai
        {
            "id": "future_plan",
            "type": "text",
            "question": "Anh/chị có kế hoạch tài chính nào trong thời gian tới?",
        },

        # 7. Rủi ro nghề nghiệp
        {
            "id": "job_risk",
            "type": "mcq",
            "question": "Ngành nghề của anh/chị có rủi ro cao không?",
            "options": [
                {"label": "Thấp"},
                {"label": "Trung bình"},
                {"label": "Cao"},
            ],
        },

        # 8. Tài sản tích lũy
        {
            "id": "asset_level",
            "type": "mcq",
            "question": "Anh/chị có tài sản tích lũy không?",
            "options": [
                {"label": "Không"},
                {"label": "Có ít"},
                {"label": "Có nhiều"},
            ],
        },

        # 9. Khả năng chịu rủi ro
        {
            "id": "risk_tolerance",
            "type": "mcq",
            "question": "Khả năng chịu rủi ro tài chính?",
            "options": [
                {"label": "Thấp"},
                {"label": "Trung bình"},
                {"label": "Cao"},
            ],
        },

        # 10. Nhận định tổng quan
        {
            "id": "self_assessment",
            "type": "text",
            "question": "Anh/chị đánh giá tình hình tài chính hiện tại như thế nào?",
        },
    ]


# =========================
# APPLY (NO CHANGE)
# =========================
def apply(value, answers):
    """
    Age → không update
    """
    return value