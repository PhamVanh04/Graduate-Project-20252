from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from api_client import get_base_url, health_check


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="CrediGuide",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

def init_session_state() -> None:
    defaults = {
        "case_context": None,
        "rag_chat_messages": [],
        "last_health_check": None,

        # Dùng cho SHAP dashboard
        "last_prediction": None,
        "previous_prediction": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .cg-card {
            border: 1px solid rgba(49, 51, 63, 0.15);
            border-radius: 16px;
            padding: 22px 22px;
            background: rgba(250, 250, 250, 0.75);
            min-height: 220px;
        }

        .cg-card h3 {
            margin-top: 0;
            margin-bottom: 10px;
        }

        .cg-muted {
            color: #6b7280;
            font-size: 0.95rem;
        }

        .cg-hero {
            padding: 26px 28px;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(235, 244, 255, 0.9), rgba(248, 250, 252, 0.9));
            border: 1px solid rgba(49, 51, 63, 0.12);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def render_backend_status() -> None:
    st.sidebar.subheader("🔌 Backend")

    base_url = get_base_url()
    st.sidebar.code(base_url)

    if st.sidebar.button("Kiểm tra kết nối API", use_container_width=True):
        st.session_state["last_health_check"] = health_check()

    status = st.session_state.get("last_health_check")

    if status is None:
        st.sidebar.info("Chưa kiểm tra kết nối.")
        return

    if status.get("status") in {"ok", "healthy", "success"}:
        st.sidebar.success("Backend đang hoạt động.")
    else:
        st.sidebar.warning("Chưa xác nhận được backend.")
        with st.sidebar.expander("Chi tiết lỗi", expanded=False):
            st.json(status)


def render_page_button(label: str, page_path: str, help_text: str) -> None:
    st.markdown(f"**{label}**")
    st.caption(help_text)

    if st.button(f"Mở {label}", use_container_width=True):
        try:
            st.switch_page(page_path)
        except Exception as e:
            st.error(
                "Không mở được trang. Hãy kiểm tra file trong thư mục `pages/`.\n\n"
                f"Đường dẫn cần có: `{page_path}`\n\n"
                f"Lỗi: {e}"
            )


# ============================================================
# SHAP DASHBOARD HELPERS
# ============================================================

FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Tỷ lệ sử dụng hạn mức tín dụng",
    "age": "Tuổi khách hàng",
    "MonthlyIncome": "Thu nhập hàng tháng",
    "NumberOfOpenCreditLinesAndLoans": "Số khoản tín dụng đang mở",
    "NumberOfTimes90DaysLate": "Số lần trễ hạn ≥ 90 ngày",
    "NumberRealEstateLoansOrLines": "Số khoản vay/hạn mức BĐS",
    "NumberOfTime60-89DaysPastDueNotWorse": "Số lần trễ hạn 60–89 ngày",
    "NumberOfTime30-59DaysPastDueNotWorse": "Số lần trễ hạn 30–59 ngày",
    "NumberOfDependents": "Số người phụ thuộc",
    "dep_missing": "Thiếu thông tin người phụ thuộc",
    "income_missing": "Thiếu thông tin thu nhập",
    "DebtRatio": "Tỷ lệ nợ",
    "DebtRatio_imp": "Tỷ lệ nợ sau xử lý",
    "TotalPastDueIncidents": "Tổng số lần quá hạn",
    "SevereDelinquencyRatio": "Tỷ lệ quá hạn nghiêm trọng",
    "DisposableIncome": "Thu nhập khả dụng",
    "HasSevereDelinquency": "Có lịch sử trễ hạn nghiêm trọng",
    "HighUtilizationFlag": "Cờ sử dụng hạn mức cao",
    "LowIncomeFlag": "Cờ thu nhập thấp",
    "MultipleDelinquencyFlag": "Cờ nhiều lần quá hạn",
    "EstimatedMonthlyDebtPayment_log": "Log nghĩa vụ trả nợ ước tính",
    "UtilizationToIncomeRatio_log": "Log tỷ lệ sử dụng hạn mức / thu nhập",
    "LoanToAssetRatio_log": "Log tỷ lệ khoản vay / tài sản",
    "DisposableIncome_negative": "Thu nhập khả dụng âm",
    "AgeGroup_Elderly_60+": "Nhóm tuổi trên 60",
    "AgeGroup_MiddleAge_36-45": "Nhóm tuổi 36–45",
    "AgeGroup_Senior_46-59": "Nhóm tuổi 46–59",
    "AgeGroup_Young_18-25": "Nhóm tuổi 18–25",
}

FEATURE_GROUPS = {
    "RevolvingUtilizationOfUnsecuredLines": "Hạn mức tín dụng",
    "HighUtilizationFlag": "Hạn mức tín dụng",
    "UtilizationToIncomeRatio_log": "Hạn mức tín dụng",

    "MonthlyIncome": "Thu nhập",
    "income_missing": "Thu nhập",
    "LowIncomeFlag": "Thu nhập",

    "DebtRatio": "Gánh nặng nợ",
    "DebtRatio_imp": "Gánh nặng nợ",
    "EstimatedMonthlyDebtPayment_log": "Gánh nặng nợ",
    "DisposableIncome": "Gánh nặng nợ",
    "DisposableIncome_negative": "Gánh nặng nợ",

    "NumberOfTime30-59DaysPastDueNotWorse": "Lịch sử quá hạn",
    "NumberOfTimes90DaysLate": "Lịch sử quá hạn",
    "NumberOfTime60-89DaysPastDueNotWorse": "Lịch sử quá hạn",
    "TotalPastDueIncidents": "Lịch sử quá hạn",
    "SevereDelinquencyRatio": "Lịch sử quá hạn",
    "HasSevereDelinquency": "Lịch sử quá hạn",
    "MultipleDelinquencyFlag": "Lịch sử quá hạn",

    "NumberOfOpenCreditLinesAndLoans": "Cấu trúc tín dụng",
    "NumberRealEstateLoansOrLines": "Cấu trúc tín dụng",
    "LoanToAssetRatio_log": "Cấu trúc tín dụng",

    "NumberOfDependents": "Nhân khẩu học",
    "dep_missing": "Nhân khẩu học",
    "age": "Nhân khẩu học",
    "AgeGroup_Elderly_60+": "Nhân khẩu học",
    "AgeGroup_MiddleAge_36-45": "Nhân khẩu học",
    "AgeGroup_Senior_46-59": "Nhân khẩu học",
    "AgeGroup_Young_18-25": "Nhân khẩu học",
}


DELINQUENCY_HISTORY_FEATURES = {
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
}


def is_zero_delinquency_feature(feature: Any, value: Any) -> bool:
    try:
        value_float = float(value)
    except Exception:
        return False

    return feature in DELINQUENCY_HISTORY_FEATURES and value_float == 0.0


def extract_prediction_from_case_context(
    case_context: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Lấy prediction từ case_context hoặc session_state.

    Hàm này viết mềm để không phụ thuộc cứng vào cấu trúc case_context.
    Hỗ trợ các key phổ biến:
    - prediction
    - last_prediction
    - pred_before
    - pred_after
    - assessment.prediction
    - credit_assessment.prediction
    """

    session_prediction = st.session_state.get("last_prediction")

    if isinstance(session_prediction, dict):
        if "shap_contribs" in session_prediction or "prob_default" in session_prediction:
            return session_prediction

    if not isinstance(case_context, dict):
        return None

    direct_keys = [
        "prediction",
        "last_prediction",
        "pred_before",
        "pred_after",
        "assessment_prediction",
    ]

    for key in direct_keys:
        value = case_context.get(key)

        if isinstance(value, dict):
            if "shap_contribs" in value or "prob_default" in value:
                return value

    nested_keys = [
        "assessment",
        "credit_assessment",
        "result",
        "prediction_result",
        "model_result",
    ]

    for parent_key in nested_keys:
        parent_value = case_context.get(parent_key)

        if not isinstance(parent_value, dict):
            continue

        for key in direct_keys:
            value = parent_value.get(key)

            if isinstance(value, dict):
                if "shap_contribs" in value or "prob_default" in value:
                    return value

        if "shap_contribs" in parent_value or "prob_default" in parent_value:
            return parent_value

    return None


def format_feature_value(value: Any) -> Any:
    try:
        value_float = float(value)

        if abs(value_float) >= 1000:
            return f"{value_float:,.2f}"

        return round(value_float, 4)

    except Exception:
        return value


def shap_to_dataframe(prediction: Optional[Dict[str, Any]]) -> pd.DataFrame:
    """
    Chuyển prediction['shap_contribs'] thành DataFrame để hiển thị.

    Quy ước CrediGuide:
    - SHAP âm: làm giảm khả năng phê duyệt, là yếu tố bất lợi.
    - SHAP dương: hỗ trợ khả năng phê duyệt, là yếu tố tích cực.
    """

    if not isinstance(prediction, dict):
        return pd.DataFrame()

    contribs = prediction.get("shap_contribs") or []

    if not contribs:
        return pd.DataFrame()

    df = pd.DataFrame(contribs)

    if df.empty or "feature" not in df.columns or "shap" not in df.columns:
        return pd.DataFrame()

    if "value" not in df.columns:
        df["value"] = None

    df["shap"] = pd.to_numeric(df["shap"], errors="coerce").fillna(0.0)

    if "raw_shap" not in df.columns:
        df["raw_shap"] = df["shap"]

    df["raw_shap"] = pd.to_numeric(df["raw_shap"], errors="coerce").fillna(df["shap"])

    zero_delinquency_mask = df.apply(
        lambda row: is_zero_delinquency_feature(row.get("feature"), row.get("value")),
        axis=1,
    ) & (df["shap"] < 0)

    df.loc[zero_delinquency_mask, "shap"] = df.loc[zero_delinquency_mask, "shap"].abs()
    df.loc[zero_delinquency_mask, "display_direction_override"] = "positive_zero_delinquency"

    df["abs_shap"] = df["shap"].abs()

    df["feature_label"] = df["feature"].map(FEATURE_LABELS).fillna(df["feature"])
    df["feature_group"] = df["feature"].map(FEATURE_GROUPS).fillna("Khác")
    df["value_display"] = df["value"].apply(format_feature_value)

    df["direction"] = df["shap"].apply(
        lambda x: "Bất lợi - làm giảm khả năng duyệt"
        if x < 0
        else "Tích cực - hỗ trợ khả năng duyệt"
    )

    if len(df) >= 3:
        q33 = float(df["abs_shap"].quantile(0.33))
        q66 = float(df["abs_shap"].quantile(0.66))
    else:
        q33 = 0.0
        q66 = float(df["abs_shap"].max())

    def impact_level(abs_shap: float) -> str:
        if abs_shap <= q33:
            return "Thấp"
        if abs_shap <= q66:
            return "Trung bình"
        return "Cao"

    df["impact_level"] = df["abs_shap"].apply(lambda x: impact_level(float(x)))

    return df.sort_values("abs_shap", ascending=False).reset_index(drop=True)


def render_prediction_summary(prediction: Optional[Dict[str, Any]]) -> None:
    if not isinstance(prediction, dict):
        st.info("Chưa có prediction để hiển thị.")
        return

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Risk band",
        prediction.get("risk_band", "N/A"),
    )

    c2.metric(
        "Risk score",
        f"{prediction.get('risk_score', 'N/A')}/100",
    )

    prob_default = prediction.get("prob_default")

    if prob_default is None:
        c3.metric("Prob(default)", "N/A")
    else:
        c3.metric("Prob(default)", f"{float(prob_default):.4f}")


def render_shap_dashboard(
    prediction: Optional[Dict[str, Any]],
    title: str = "📊 SHAP Dashboard",
) -> None:
    st.subheader(title)

    st.caption(
        "Dashboard giải thích các yếu tố ảnh hưởng đến khả năng phê duyệt. "
        "Trong CrediGuide, SHAP âm là yếu tố bất lợi, SHAP dương là yếu tố tích cực."
    )

    if not isinstance(prediction, dict):
        st.info(
            "Chưa có prediction. Hãy chạy hồ sơ ở trang **Credit Assessment** "
            "hoặc mở một case đã có kết quả dự đoán."
        )
        return

    render_prediction_summary(prediction)

    df = shap_to_dataframe(prediction)

    if df.empty:
        st.warning(
            "Prediction hiện tại chưa có `shap_contribs`, nên chưa thể hiển thị SHAP dashboard."
        )

        with st.expander("Xem prediction hiện tại", expanded=False):
            st.json(prediction)

        return

    adverse = df[df["shap"] < 0].copy()
    positive = df[df["shap"] > 0].copy()

    tab_overview, tab_adverse, tab_positive, tab_group = st.tabs(
        [
            "Tổng quan",
            "Yếu tố bất lợi",
            "Yếu tố tích cực",
            "Theo nhóm nghiệp vụ",
        ]
    )

    with tab_overview:
        metric_col1, metric_col2, metric_col3 = st.columns(3)

        metric_col1.metric("Số yếu tố bất lợi", len(adverse))
        metric_col2.metric("Số yếu tố tích cực", len(positive))
        metric_col3.metric("Tổng số feature", len(df))

        st.markdown("#### Top yếu tố ảnh hưởng mạnh nhất")

        top_df = df.head(10)

        display_df = top_df[
            [
                "feature_label",
                "feature_group",
                "value_display",
                "shap",
                "direction",
                "impact_level",
            ]
        ].rename(
            columns={
                "feature_label": "Yếu tố",
                "feature_group": "Nhóm nghiệp vụ",
                "value_display": "Giá trị",
                "shap": "SHAP",
                "direction": "Chiều tác động",
                "impact_level": "Mức ảnh hưởng",
            }
        )

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        chart_df = top_df[["feature_label", "shap"]].set_index("feature_label")
        st.bar_chart(chart_df)

    with tab_adverse:
        st.markdown("#### Các yếu tố làm giảm khả năng phê duyệt")

        if adverse.empty:
            st.success("Không có yếu tố SHAP âm trong prediction hiện tại.")
        else:
            display_df = adverse.head(10)[
                [
                    "feature_label",
                    "feature_group",
                    "value_display",
                    "shap",
                    "abs_shap",
                ]
            ].rename(
                columns={
                    "feature_label": "Yếu tố bất lợi",
                    "feature_group": "Nhóm nghiệp vụ",
                    "value_display": "Giá trị hiện tại",
                    "shap": "SHAP",
                    "abs_shap": "Độ lớn tác động",
                }
            )

            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.bar_chart(
                adverse.head(10)[["feature_label", "shap"]].set_index("feature_label")
            )

            st.markdown("##### Nhận định nghiệp vụ")

            for _, row in adverse.head(5).iterrows():
                st.write(
                    f"- **{row['feature_label']}** thuộc nhóm **{row['feature_group']}** "
                    f"đang làm giảm khả năng phê duyệt với SHAP = `{row['shap']:.4f}`."
                )

    with tab_positive:
        st.markdown("#### Các yếu tố hỗ trợ khả năng phê duyệt")

        if positive.empty:
            st.warning("Không có yếu tố SHAP dương trong prediction hiện tại.")
        else:
            display_df = positive.head(10)[
                [
                    "feature_label",
                    "feature_group",
                    "value_display",
                    "shap",
                    "abs_shap",
                ]
            ].rename(
                columns={
                    "feature_label": "Yếu tố tích cực",
                    "feature_group": "Nhóm nghiệp vụ",
                    "value_display": "Giá trị hiện tại",
                    "shap": "SHAP",
                    "abs_shap": "Độ lớn tác động",
                }
            )

            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.bar_chart(
                positive.head(10)[["feature_label", "shap"]].set_index("feature_label")
            )

    with tab_group:
        st.markdown("#### Tổng hợp tác động theo nhóm nghiệp vụ")

        group_df = (
            df.groupby("feature_group", as_index=False)
            .agg(
                total_shap=("shap", "sum"),
                total_abs_shap=("abs_shap", "sum"),
                n_features=("feature", "count"),
            )
            .sort_values("total_abs_shap", ascending=False)
        )

        display_df = group_df.rename(
            columns={
                "feature_group": "Nhóm nghiệp vụ",
                "total_shap": "Tổng SHAP",
                "total_abs_shap": "Tổng độ lớn tác động",
                "n_features": "Số feature",
            }
        )

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.bar_chart(group_df.set_index("feature_group")[["total_shap"]])


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("💳 CrediGuide")
    st.caption("Credit Assessment + Dynamic Questioning + Agentic RAG")

    st.divider()

    render_backend_status()

    st.divider()

    st.subheader("📌 Điều hướng nhanh")

    try:
        st.page_link(
            "pages/1_Credit_Assessment.py",
            label="1. Credit Assessment",
            icon="📊",
        )
        st.page_link(
            "pages/2_Chatbot_RAG.py",
            label="2. Chatbot RAG",
            icon="🤖",
        )
    except Exception:
        st.caption(
            "Nếu Streamlit của bạn chưa hỗ trợ `st.page_link`, "
            "hãy dùng các nút điều hướng ở màn hình chính."
        )

    st.divider()

    if st.button("Xóa toàn bộ trạng thái frontend", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ============================================================
# MAIN
# ============================================================

st.markdown(
    """
    <div class="cg-hero">
        <h1>💳 CrediGuide – Hệ thống hỗ trợ thẩm định tín dụng</h1>
        <p class="cg-muted">
            Nền tảng tích hợp dự đoán rủi ro tín dụng, giải thích SHAP,
            sinh câu hỏi thẩm định động, OCR CCCD và chatbot Agentic RAG
            hỗ trợ tra cứu nghiệp vụ.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        <div class="cg-card">
            <h3>📊 Credit Assessment</h3>
            <p class="cg-muted">
                Nhập thông tin khách hàng, gọi mô hình dự đoán rủi ro,
                xem risk score, risk band, SHAP và sinh câu hỏi thẩm định động.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_page_button(
        label="Credit Assessment",
        page_path="pages/1_Credit_Assessment.py",
        help_text="Luồng: raw input → predict → SHAP → questions → update → predict lại.",
    )

with col2:
    st.markdown(
        """
        <div class="cg-card">
            <h3>🤖 Chatbot RAG</h3>
            <p class="cg-muted">
                Hỏi đáp kiến thức tín dụng từ kho tài liệu: pháp lý,
                biểu phí, lãi suất, quy trình, sản phẩm và nghiệp vụ ngân hàng.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_page_button(
        label="Chatbot RAG",
        page_path="pages/2_Chatbot_RAG.py",
        help_text="Luồng: câu hỏi → retrieval → context → LLM → câu trả lời có nguồn.",
    )

st.markdown("---")

st.subheader("🧭 Luồng nghiệp vụ đề xuất")

st.markdown(
    """
    1. Vào **Credit Assessment** để nhập hồ sơ khách hàng và chạy dự đoán rủi ro.
    2. Xem các yếu tố SHAP bất lợi và danh sách câu hỏi thẩm định động.
    3. Cập nhật câu trả lời của khách hàng và chạy lại mô hình nếu cần.
    4. Dùng **Chatbot RAG** để tra cứu kiến thức nghiệp vụ, pháp lý, biểu phí, lãi suất.
    """
)

st.subheader("📦 Trạng thái hiện tại")

case_context = st.session_state.get("case_context")

status_col1, status_col2 = st.columns(2)

with status_col1:
    st.metric(
        "Case context",
        "Có" if case_context else "Chưa có",
    )

with status_col2:
    st.metric(
        "RAG messages",
        len(st.session_state.get("rag_chat_messages", [])),
    )

if case_context:
    with st.expander("Xem case context hiện tại", expanded=False):
        st.json(case_context)
else:
    st.info(
        "Chưa có case context. Hãy chạy một hồ sơ ở trang **Credit Assessment**."
    )


# ============================================================
# SHAP DASHBOARD SECTION
# ============================================================

st.markdown("---")

current_prediction = extract_prediction_from_case_context(case_context)

render_shap_dashboard(
    current_prediction,
    title="📊 Dashboard giải thích SHAP từ hồ sơ hiện tại",
)


st.markdown("---")

st.caption(
    "Lưu ý: frontend chỉ gọi backend qua API. Không import trực tiếp model, "
    "AgentService hoặc các module xử lý của backend trong Streamlit."
)
