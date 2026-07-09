# adjustable/debt_ratio.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(current_dti: float) -> List[Dict[str, Any]]:
    """
    9 câu hỏi đánh giá lại DebtRatio (DTI)
    """

    return [

        # Câu 2
        {
            "id": "payoff_soon",
            "question": "Trong 3 tháng tới có khoản vay nào sẽ tất toán không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có (1 khoản nhỏ)", "multiplier": 0.9},
                {"label": "Có (khoản lớn)", "multiplier": 0.75},
            ],
        },

        # Câu 3
        {
            "id": "restructure",
            "question": "Anh/chị có thể cơ cấu lại khoản vay để giảm nghĩa vụ hàng tháng không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có thể", "multiplier": 0.9},
                {"label": "Đã thực hiện", "multiplier": 0.8},
            ],
        },

        # Câu 4
        {
            "id": "closed_not_updated",
            "question": "Có khoản nợ nào đã trả xong nhưng chưa được cập nhật không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.85},
            ],
        },

        # Câu 5
        {
            "id": "loan_type",
            "question": "Các khoản nợ chính hiện tại là loại nào?",
            "options": [
                {"label": "Tiêu dùng ngắn hạn", "multiplier": 1.1},
                {"label": "Thẻ tín dụng", "multiplier": 1.05},
                {"label": "Vay thế chấp", "multiplier": 0.9},
            ],
        },

        # Câu 6
        {
            "id": "credit_util",
            "question": "Anh/chị đang sử dụng bao nhiêu % hạn mức tín dụng?",
            "options": [
                {"label": "<30%", "multiplier": 0.9},
                {"label": "30-70%", "multiplier": 1.0},
                {"label": ">70%", "multiplier": 1.1},
            ],
        },

        # Câu 7
        {
            "id": "income_change",
            "question": "Thu nhập của anh/chị gần đây có tăng không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có tăng nhẹ", "multiplier": 0.9},
                {"label": "Tăng mạnh", "multiplier": 0.8},
            ],
        },

        # Câu 8
        {
            "id": "temporary_expense",
            "question": "Hiện tại có khoản chi phí tạm thời làm tăng nghĩa vụ tài chính không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có (ngắn hạn)", "multiplier": 0.9},
                {"label": "Có (dài hạn)", "multiplier": 1.1},
            ],
        },

        # Câu 9
        {
            "id": "asset_support",
            "question": "Anh/chị có tài sản có thể bán/thu hồi để giảm nợ không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.85},
            ],
        },

        # Câu 10
        {
            "id": "debt_stability",
            "question": "Nghĩa vụ trả nợ hàng tháng có ổn định không?",
            "options": [
                {"label": "Biến động cao", "multiplier": 1.1},
                {"label": "Ổn định", "multiplier": 1.0},
                {"label": "Giảm dần", "multiplier": 0.9},
            ],
        },
    ]


# =========================
# APPLY LOGIC
# =========================
def apply(current_dti: float, answers: Dict[str, int], questions: List[Dict]):

    new_dti = current_dti

    for q in questions:
        qid = q["id"]

        if qid not in answers:
            continue

        opt_index = answers[qid]
        opt = q["options"][opt_index]

        if "multiplier" in opt:
            new_dti *= opt["multiplier"]

    # =========================
    # ANTI-CHEAT RULE
    # =========================

    # Không cho giảm quá sâu
    new_dti = max(new_dti, current_dti * 0.5)

    # clamp range hợp lý
    new_dti = min(max(new_dti, 0.05), 1.5)

    return new_dti


# =========================
# DEBUG / TEST
# =========================
def simulate(current_dti: float):

    qs = build_questions(current_dti)

    # chọn option đầu tiên cho tất cả
    answers = {q["id"]: 0 for q in qs}

    return apply(current_dti, answers, qs)