# adjustable/utilization.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(current_util: float) -> List[Dict[str, Any]]:
    """
    9 câu hỏi đánh giá lại Revolving Utilization
    """

    return [

        # Câu 2
        {
            "id": "paydown_plan",
            "question": "Anh/chị có kế hoạch thanh toán bớt dư nợ thẻ trong thời gian gần không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có (một phần)", "multiplier": 0.9},
                {"label": "Có (phần lớn)", "multiplier": 0.7},
            ],
        },

        # Câu 3
        {
            "id": "usage_frequency",
            "question": "Mức độ sử dụng thẻ tín dụng của anh/chị như thế nào?",
            "options": [
                {"label": "Ít sử dụng", "multiplier": 0.8},
                {"label": "Bình thường", "multiplier": 1.0},
                {"label": "Thường xuyên", "multiplier": 1.1},
            ],
        },

        # Câu 4
        {
            "id": "full_payment",
            "question": "Anh/chị có thanh toán toàn bộ dư nợ mỗi kỳ không?",
            "options": [
                {"label": "Luôn luôn", "multiplier": 0.7},
                {"label": "Thỉnh thoảng", "multiplier": 0.9},
                {"label": "Không", "multiplier": 1.1},
            ],
        },

        # Câu 5
        {
            "id": "abnormal_spending",
            "question": "Hiện tại có khoản chi tiêu lớn bất thường làm tăng dư nợ không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có (ngắn hạn)", "multiplier": 0.85},
                {"label": "Có (dài hạn)", "multiplier": 1.1},
            ],
        },

        # Câu 6
        {
            "id": "limit_increase",
            "question": "Anh/chị có khả năng tăng hạn mức tín dụng không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có thể", "multiplier": 0.9},
                {"label": "Đã tăng", "multiplier": 0.8},
            ],
        },

        # Câu 7
        {
            "id": "num_cards",
            "question": "Anh/chị có nhiều thẻ tín dụng không?",
            "options": [
                {"label": "1 thẻ", "multiplier": 1.0},
                {"label": "2–3 thẻ", "multiplier": 0.9},
                {"label": ">3 thẻ", "multiplier": 0.85},
            ],
        },

        # Câu 8
        {
            "id": "balance_transfer",
            "question": "Anh/chị có chuyển dư nợ thẻ sang khoản vay khác không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có (một phần)", "multiplier": 0.85},
                {"label": "Có (phần lớn)", "multiplier": 0.7},
            ],
        },

        # Câu 9
        {
            "id": "spending_type",
            "question": "Anh/chị sử dụng thẻ chủ yếu cho mục đích nào?",
            "options": [
                {"label": "Chi tiêu thiết yếu", "multiplier": 0.95},
                {"label": "Mua sắm lớn", "multiplier": 1.05},
                {"label": "Đầu tư/kinh doanh", "multiplier": 1.1},
            ],
        },

        # Câu 10
        {
            "id": "future_balance",
            "question": "Trong 1–3 tháng tới, dư nợ thẻ sẽ như thế nào?",
            "options": [
                {"label": "Giảm mạnh", "multiplier": 0.7},
                {"label": "Giảm nhẹ", "multiplier": 0.9},
                {"label": "Giữ nguyên", "multiplier": 1.0},
                {"label": "Tăng", "multiplier": 1.1},
            ],
        },
    ]


# =========================
# APPLY LOGIC
# =========================
def apply(current_util: float, answers: Dict[str, int], questions: List[Dict]):

    new_util = current_util

    for q in questions:
        qid = q["id"]

        if qid not in answers:
            continue

        opt_index = answers[qid]
        opt = q["options"][opt_index]

        if "multiplier" in opt:
            new_util *= opt["multiplier"]

    # =========================
    # ANTI-CHEAT
    # =========================

    # không cho giảm quá sâu
    new_util = max(new_util, current_util * 0.4)

    # clamp hợp lệ (0 → 1)
    new_util = min(max(new_util, 0.01), 1.0)

    return new_util


# =========================
# DEBUG
# =========================
def simulate(current_util: float):

    qs = build_questions(current_util)

    # chọn option đầu tiên
    answers = {q["id"]: 0 for q in qs}

    return apply(current_util, answers, qs)