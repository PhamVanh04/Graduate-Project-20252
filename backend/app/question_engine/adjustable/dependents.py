# adjustable/dependents.py

from typing import Dict, Any, List


# =========================
# BUILD QUESTIONS
# =========================
def build_questions(current_value: float) -> List[Dict[str, Any]]:
    """
    9 câu hỏi (Câu 2 → Câu 10) đánh giá lại NumberOfDependents
    """

    return [

        # Câu 2
        {
            "id": "dependents_income",
            "question": "Trong số người phụ thuộc, có ai có thu nhập không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có 1 người", "multiplier": 0.9},
                {"label": "Có nhiều", "multiplier": 0.8},
            ],
        },

        # Câu 3
        {
            "id": "dependency_level",
            "question": "Mức độ phụ thuộc tài chính của họ như thế nào?",
            "options": [
                {"label": "Phụ thuộc hoàn toàn", "multiplier": 1.1},
                {"label": "Một phần", "multiplier": 1.0},
                {"label": "Ít phụ thuộc", "multiplier": 0.9},
            ],
        },

        # Câu 4
        {
            "id": "expense_ratio",
            "question": "Chi phí nuôi dưỡng người phụ thuộc chiếm bao nhiêu thu nhập?",
            "options": [
                {"label": ">50%", "multiplier": 1.2},
                {"label": "20–50%", "multiplier": 1.0},
                {"label": "<20%", "multiplier": 0.85},
            ],
        },

        # Câu 5
        {
            "id": "future_dependents",
            "question": "Trong thời gian tới có người phụ thuộc nào sẽ không còn phụ thuộc không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có 1 người", "multiplier": 0.9},
                {"label": "Có nhiều", "multiplier": 0.8},
            ],
        },

        # Câu 6
        {
            "id": "external_support",
            "question": "Anh/chị có nhận hỗ trợ tài chính từ người khác để chăm sóc người phụ thuộc không?",
            "options": [
                {"label": "Không", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.85},
            ],
        },

        # Câu 7
        {
            "id": "dependent_type",
            "question": "Người phụ thuộc chủ yếu thuộc nhóm nào?",
            "options": [
                {"label": "Trẻ em", "multiplier": 1.1},
                {"label": "Người lớn", "multiplier": 1.0},
                {"label": "Có thể tự chủ", "multiplier": 0.9},
            ],
        },

        # Câu 8
        {
            "id": "dependency_trend",
            "question": "Tình trạng phụ thuộc trong thời gian tới?",
            "options": [
                {"label": "Tăng", "multiplier": 1.1},
                {"label": "Ổn định", "multiplier": 1.0},
                {"label": "Giảm", "multiplier": 0.9},
            ],
        },

        # Câu 9
        {
            "id": "data_accuracy",
            "question": "Thông tin số người phụ thuộc trước đó có chính xác không?",
            "options": [
                {"label": "Chính xác", "multiplier": 1.0},
                {"label": "Có thể thấp hơn thực tế", "multiplier": 1.1},
                {"label": "Có thể cao hơn thực tế", "multiplier": 0.9},
            ],
        },

        # Câu 10
        {
            "id": "financial_independence",
            "question": "Những người phụ thuộc có khả năng tự chủ tài chính trong tương lai không?",
            "options": [
                {"label": "Không", "multiplier": 1.1},
                {"label": "Một phần", "multiplier": 1.0},
                {"label": "Có", "multiplier": 0.9},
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
    # ANTI-CHEAT
    # =========================

    # Không giảm quá sâu
    new_value = max(new_value, current_value * 0.5)

    # Không tăng quá mạnh
    new_value = min(new_value, current_value * 1.5)

    # Không âm
    new_value = max(new_value, 0)

    return round(new_value)


# =========================
# DEBUG
# =========================
def simulate(current_value: float):

    qs = build_questions(current_value)

    # chọn option đầu tiên
    answers = {q["id"]: 0 for q in qs}

    return apply(current_value, answers, qs)