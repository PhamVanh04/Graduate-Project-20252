# adjustable/open_credit.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(current_value: float) -> List[Dict[str, Any]]:
    """
    10 câu hỏi đánh giá lại NumberOfOpenCreditLinesAndLoans
    """

    return [

        # 1. Xác minh thực tế
        {
            "id": "verify_count",
            "question": "Hiện tại anh/chị có bao nhiêu khoản tín dụng đang hoạt động thực sự?",
            "options": [
                {"label": "Ít hơn dữ liệu", "multiplier": 0.8},
                {"label": "Đúng", "multiplier": 1.0},
                {"label": "Nhiều hơn", "multiplier": 1.2},
            ],
        },

        # 2. Khoản không sử dụng
        {
            "id": "inactive_lines",
            "question": "Có khoản tín dụng nào không sử dụng nhưng vẫn còn mở không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có 1–2 khoản", "multiplier": 0.9},
                {"label": "Có nhiều", "multiplier": 0.8},
            ],
        },

        # 3. Sắp đóng
        {
            "id": "closing_soon",
            "question": "Trong 3 tháng tới có khoản nào sẽ đóng không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có 1 khoản", "multiplier": 0.9},
                {"label": "Có nhiều", "multiplier": 0.8},
            ],
        },

        # 4. Loại khoản vay
        {
            "id": "loan_type",
            "question": "Các khoản vay hiện tại chủ yếu là loại nào?",
            "options": [
                {"label": "Tiêu dùng ngắn hạn", "multiplier": 1.1},
                {"label": "Thẻ tín dụng", "multiplier": 1.0},
                {"label": "Vay thế chấp", "multiplier": 0.9},
            ],
        },

        # 5. Mức độ sử dụng
        {
            "id": "usage_level",
            "question": "Các khoản credit line đang được sử dụng như thế nào?",
            "options": [
                {"label": "Ít sử dụng", "multiplier": 0.9},
                {"label": "Bình thường", "multiplier": 1.0},
                {"label": "Sử dụng nhiều", "multiplier": 1.1},
            ],
        },

        # 6. Khoản không cần thiết
        {
            "id": "unnecessary",
            "question": "Có khoản vay nào mở nhưng không thực sự cần thiết không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.85},
            ],
        },

        # 7. Mục đích mở nhiều khoản
        {
            "id": "purpose",
            "question": "Anh/chị mở nhiều khoản tín dụng để làm gì?",
            "options": [
                {"label": "Quản lý tài chính", "multiplier": 0.9},
                {"label": "Tiêu dùng", "multiplier": 1.0},
                {"label": "Đầu tư/kinh doanh", "multiplier": 1.1},
            ],
        },

        # 8. Kế hoạch giảm
        {
            "id": "reduce_plan",
            "question": "Anh/chị có kế hoạch giảm số lượng khoản vay không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.85},
            ],
        },

        # 9. Khoản mới mở
        {
            "id": "new_accounts",
            "question": "Trong 6 tháng gần đây có mở thêm khoản tín dụng mới không?",
            "options": [
                {"label": "Không", "multiplier": 0.95},
                {"label": "Có 1 khoản", "multiplier": 1.05},
                {"label": "Có nhiều", "multiplier": 1.2},
            ],
        },

        # 10. Khả năng quản lý
        {
            "id": "management",
            "question": "Anh/chị có gặp khó khăn trong việc quản lý nhiều khoản tín dụng không?",
            "options": [
                {"label": "Không", "multiplier": 0.9},
                {"label": "Thỉnh thoảng", "multiplier": 1.0},
                {"label": "Có", "multiplier": 1.1},
            ],
        },
    ]


# =========================
# APPLY LOGIC
# =========================
def apply(current_value: float, answers: Dict[str, int], questions: List[Dict]):

    new_value = current_value

    for q in questions:
        qid = q["id"]

        if qid not in answers:
            continue

        opt_index = answers[qid]
        opt = q["options"][opt_index]

        if "multiplier" in opt:
            new_value *= opt["multiplier"]

    # =========================
    # ANTI-CHEAT RULES
    # =========================

    # Không cho giảm quá sâu
    new_value = max(new_value, current_value * 0.5)

    # Không cho tăng quá mạnh
    new_value = min(new_value, current_value * 1.5)

    # Không cho về 0
    new_value = max(new_value, 1)

    return round(new_value)


# =========================
# DEBUG
# =========================
def simulate(current_value: float):

    qs = build_questions(current_value)

    # chọn option đầu tiên cho tất cả
    answers = {q["id"]: 0 for q in qs}

    return apply(current_value, answers, qs)