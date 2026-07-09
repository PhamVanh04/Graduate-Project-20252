# adjustable/income.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(current_income: float) -> List[Dict[str, Any]]:
    """
    Return full 10-question set for MonthlyIncome
    """

    return [
        # 1. Income level
        {
            "id": "income_level",
            "question": "Thu nhập thực tế so với khai báo?",
            "options": [
                {"label": "Thấp hơn (~20%)", "multiplier": 0.8},
                {"label": "Đúng", "multiplier": 1.0},
                {"label": "Cao hơn (~20%)", "multiplier": 1.2},
                {"label": "Cao hơn nhiều (~40%)", "multiplier": 1.4},
            ],
        },

        # 2. Side income
        {
            "id": "income_side",
            "question": "Anh/chị có nguồn thu nhập phụ không?",
            "options": [
                {"label": "Không có", "bonus": 0.0},
                {"label": "Có nhưng không ổn định", "bonus": 0.1},
                {"label": "Có và ổn định", "bonus": 0.2},
            ],
        },

        # 3. Salary type
        {
            "id": "salary_type",
            "question": "Hình thức nhận lương?",
            "options": [
                {"label": "Tiền mặt", "multiplier": 0.9},
                {"label": "Chuyển khoản", "multiplier": 1.0},
                {"label": "Có sao kê đầy đủ", "multiplier": 1.1},
            ],
        },

        # 4. Job tenure
        {
            "id": "job_tenure",
            "question": "Thời gian làm việc hiện tại?",
            "options": [
                {"label": "< 6 tháng", "multiplier": 0.8},
                {"label": "6–12 tháng", "multiplier": 0.9},
                {"label": "> 1 năm", "multiplier": 1.0},
                {"label": "> 3 năm", "multiplier": 1.1},
            ],
        },

        # 5. Job type
        {
            "id": "job_type",
            "question": "Loại công việc hiện tại?",
            "options": [
                {"label": "Freelance / không ổn định", "multiplier": 0.85},
                {"label": "Hợp đồng", "multiplier": 0.95},
                {"label": "Chính thức", "multiplier": 1.0},
                {"label": "Nhà nước / công ty lớn", "multiplier": 1.1},
            ],
        },

        # 6. Income trend
        {
            "id": "income_trend",
            "question": "Thu nhập 6 tháng gần đây?",
            "options": [
                {"label": "Giảm", "multiplier": 0.85},
                {"label": "Ổn định", "multiplier": 1.0},
                {"label": "Tăng", "multiplier": 1.1},
            ],
        },

        # 7. Bonus
        {
            "id": "bonus",
            "question": "Có thưởng/bonus không?",
            "options": [
                {"label": "Không", "bonus": 0.0},
                {"label": "Không đều", "bonus": 0.05},
                {"label": "Đều", "bonus": 0.15},
            ],
        },

        # 8. Household income
        {
            "id": "household_income",
            "question": "Có thêm người đóng góp thu nhập?",
            "options": [
                {"label": "Không", "bonus": 0.0},
                {"label": "1 người", "bonus": 0.1},
                {"label": ">1 người", "bonus": 0.2},
            ],
        },

        # 9. Expense pressure
        {
            "id": "expense",
            "question": "Chi phí cố định hàng tháng?",
            "options": [
                {"label": "Cao (>70%)", "multiplier": 0.8},
                {"label": "Trung bình", "multiplier": 1.0},
                {"label": "Thấp", "multiplier": 1.1},
            ],
        },

        # 10. Proof
        {
            "id": "proof",
            "question": "Khả năng chứng minh thu nhập?",
            "options": [
                {"label": "Không có", "multiplier": 0.85},
                {"label": "Một phần", "multiplier": 0.95},
                {"label": "Đầy đủ", "multiplier": 1.1},
            ],
        },
    ]


# =========================
# APPLY ANSWERS
# =========================
def apply(current_income: float, answers: Dict[str, int], questions: List[Dict]):

    new_income = current_income

    for q in questions:
        qid = q["id"]

        if qid not in answers:
            continue

        opt_index = answers[qid]
        opt = q["options"][opt_index]

        # multiplier
        if "multiplier" in opt:
            new_income *= opt["multiplier"]

        # bonus (additive percentage)
        if "bonus" in opt:
            new_income *= (1 + opt["bonus"])

    # =========================
    # ANTI-HACK RULE
    # =========================
    new_income = min(new_income, current_income * 2)

    return new_income


# =========================
# OPTIONAL: DEBUG FUNCTION
# =========================
def simulate(current_income: float):

    qs = build_questions(current_income)

    # giả lập chọn option đầu tiên cho tất cả
    answers = {q["id"]: 0 for q in qs}

    new_income = apply(current_income, answers, qs)

    return new_income