import json
from html import escape

import pandas as pd
import streamlit as st

from api_client import predict, get_questions, update, get_risk_explanation


# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="CrediGuide - Credit Assessment",
    page_icon="💳",
    layout="wide"
)

st.markdown(
    """
    <style>
        .cg-score-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
            margin: 0.75rem 0 1rem;
        }

        .cg-score-card {
            border: 1px solid rgba(49, 51, 63, 0.14);
            border-radius: 8px;
            padding: 16px 18px;
            background: #ffffff;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }

        .cg-score-card.lgbm {
            border-top: 4px solid #64748b;
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        }

        .cg-score-card.calibrated {
            border-top: 4px solid #0f766e;
            background: linear-gradient(180deg, #ffffff 0%, #f0fdfa 100%);
        }

        .cg-score-label {
            color: #475569;
            font-size: 0.86rem;
            font-weight: 700;
            text-transform: uppercase;
        }

        .cg-score-value {
            color: #0f172a;
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.1;
            margin-top: 8px;
        }

        .cg-score-value span {
            color: #64748b;
            font-size: 0.95rem;
            font-weight: 700;
        }

        .cg-score-meta {
            align-items: center;
            color: #334155;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }

        .cg-pill {
            border: 1px solid rgba(100, 116, 139, 0.28);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.78);
            color: #334155;
            font-size: 0.82rem;
            font-weight: 650;
            padding: 3px 9px;
        }

        .cg-delta {
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 3px 9px;
        }

        .cg-delta.good {
            background: #dcfce7;
            color: #166534;
        }

        .cg-delta.bad {
            background: #fee2e2;
            color: #991b1b;
        }

        .cg-delta.neutral {
            background: #e2e8f0;
            color: #334155;
        }

        @media (max-width: 760px) {
            .cg-score-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

RAW_COLS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

ALLOW_MISSING = {
    "MonthlyIncome",
    "NumberOfDependents",
}


# =========================
# HELPER FUNCTIONS
# =========================
def init_state():
    defaults = {
        "raw_input": None,
        "prediction": None,
        "question_blocks": [],
        "answers": {},
        "updated_raw": None,
        "updated_prediction": None,
        "explain": [],
        "risk_report": None,
        "risk_report_error": None,
        "updated_risk_report": None,
        "updated_risk_report_error": None,
        "last_error": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_result_state():
    st.session_state["prediction"] = None
    st.session_state["question_blocks"] = []
    st.session_state["answers"] = {}
    st.session_state["updated_raw"] = None
    st.session_state["updated_prediction"] = None
    st.session_state["explain"] = []
    st.session_state["risk_report"] = None
    st.session_state["risk_report_error"] = None
    st.session_state["updated_risk_report"] = None
    st.session_state["updated_risk_report_error"] = None
    st.session_state["last_error"] = None


def safe_float(value, allow_null=False):
    if value is None:
        return None if allow_null else None

    text = str(value).strip()

    if text == "":
        return None if allow_null else None

    if text.lower() in {"none", "null", "nan", "na"}:
        return None if allow_null else None

    try:
        text = text.replace(",", ".")
        return float(text)
    except Exception:
        return None


def _to_float(value, default=None):
    if value is None:
        return default

    try:
        return float(value)
    except Exception:
        return default


def _score_from_prob(score, prob):
    if score is not None:
        try:
            return int(round(float(score)))
        except Exception:
            return None

    if prob is None:
        return None

    return int(round(float(prob) * 100))


def _format_prob(value):
    value = _to_float(value)
    if value is None:
        return "N/A"

    return f"{value:.4f}"


def _format_score(score):
    if score is None:
        return "N/A"

    return f"{int(score)}/100"


def _prediction_score_view(pred):
    lgbm_prob = _to_float(
        pred.get("lgbm_prob_default", pred.get("raw_prob_default", pred.get("prob_default")))
    )
    calibrated_prob = _to_float(pred.get("calibrated_prob_default", pred.get("prob_default")))

    lgbm_score = _score_from_prob(
        pred.get("lgbm_risk_score", pred.get("raw_risk_score")),
        lgbm_prob,
    )
    calibrated_score = _score_from_prob(
        pred.get("calibrated_risk_score", pred.get("risk_score")),
        calibrated_prob,
    )

    return {
        "lgbm": {
            "prob": lgbm_prob,
            "score": lgbm_score,
            "band": pred.get("lgbm_risk_band", pred.get("raw_risk_band", pred.get("risk_band", "N/A"))),
        },
        "calibrated": {
            "prob": calibrated_prob,
            "score": calibrated_score,
            "band": pred.get("calibrated_risk_band", pred.get("risk_band", "N/A")),
        },
        "delta_prob": (
            calibrated_prob - lgbm_prob
            if calibrated_prob is not None and lgbm_prob is not None
            else None
        ),
        "delta_score": (
            calibrated_score - lgbm_score
            if calibrated_score is not None and lgbm_score is not None
            else None
        ),
        "calibration_applied": bool(pred.get("calibration_applied", False)),
    }


def _delta_class(delta_value):
    if delta_value is None or abs(float(delta_value)) < 1e-12:
        return "neutral"

    return "good" if float(delta_value) < 0 else "bad"


def render_model_score_panel(pred):
    scores = _prediction_score_view(pred)
    lgbm = scores["lgbm"]
    calibrated = scores["calibrated"]

    lgbm_score = lgbm["score"]
    calibrated_score = calibrated["score"]
    delta_prob = scores["delta_prob"]
    delta_score = scores["delta_score"]

    delta_prob_text = "N/A" if delta_prob is None else f"PD {delta_prob:+.4f}"
    delta_score_text = "N/A" if delta_score is None else f"Score {delta_score:+d}"
    delta_class = _delta_class(delta_prob)

    lgbm_score_html = (
        "N/A"
        if lgbm_score is None
        else f"{lgbm_score}<span>/100</span>"
    )
    calibrated_score_html = (
        "N/A"
        if calibrated_score is None
        else f"{calibrated_score}<span>/100</span>"
    )

    st.markdown(
        f"""
        <div class="cg-score-grid">
            <div class="cg-score-card lgbm">
                <div class="cg-score-label">LightGBM gốc</div>
                <div class="cg-score-value">{lgbm_score_html}</div>
                <div class="cg-score-meta">
                    <span class="cg-pill">PD {_format_prob(lgbm["prob"])}</span>
                </div>
            </div>
            <div class="cg-score-card calibrated">
                <div class="cg-score-label">Sau calibration</div>
                <div class="cg-score-value">{calibrated_score_html}</div>
                <div class="cg-score-meta">
                    <span class="cg-pill">PD {_format_prob(calibrated["prob"])}</span>
                    <span class="cg-pill">Band {escape(str(calibrated["band"]))}</span>
                    <span class="cg-delta {delta_class}">{escape(delta_prob_text)}</span>
                    <span class="cg-delta {delta_class}">{escape(delta_score_text)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(title, pred):
    if not pred:
        return

    st.markdown(f"### {title}")
    render_model_score_panel(pred)

    top_negative = pred.get("top_negative_approval", [])
    if top_negative:
        st.markdown("**Top yếu tố làm giảm khả năng phê duyệt:**")
        st.write(", ".join(top_negative[:10]))


def render_delta(before, after):
    if not before or not after:
        return

    st.markdown("### So sánh trước / sau")

    before_scores = _prediction_score_view(before)
    after_scores = _prediction_score_view(after)

    before_calibrated = before_scores["calibrated"]
    after_calibrated = after_scores["calibrated"]
    before_lgbm = before_scores["lgbm"]
    after_lgbm = after_scores["lgbm"]

    before_calibrated_prob = before_calibrated["prob"]
    after_calibrated_prob = after_calibrated["prob"]
    before_lgbm_prob = before_lgbm["prob"]
    after_lgbm_prob = after_lgbm["prob"]

    before_calibrated_score = before_calibrated["score"] or 0
    after_calibrated_score = after_calibrated["score"] or 0
    before_lgbm_score = before_lgbm["score"] or 0
    after_lgbm_score = after_lgbm["score"] or 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "PD sau calibration",
        _format_prob(after_calibrated_prob),
        delta=(
            f"{after_calibrated_prob - before_calibrated_prob:+.4f}"
            if after_calibrated_prob is not None and before_calibrated_prob is not None
            else None
        ),
    )

    c2.metric(
        "Score sau calibration",
        _format_score(after_calibrated_score),
        delta=f"{after_calibrated_score - before_calibrated_score:+d}",
    )

    c3.metric(
        "PD LightGBM gốc",
        _format_prob(after_lgbm_prob),
        delta=(
            f"{after_lgbm_prob - before_lgbm_prob:+.4f}"
            if after_lgbm_prob is not None and before_lgbm_prob is not None
            else None
        ),
    )

    c4.metric(
        "Score LightGBM gốc",
        _format_score(after_lgbm_score),
        delta=f"{after_lgbm_score - before_lgbm_score:+d}",
    )

    st.caption(
        "Risk band sau calibration: "
        f"{before_calibrated.get('band', 'N/A')} → {after_calibrated.get('band', 'N/A')}"
    )


def render_shap_table(pred):
    shap_contribs = pred.get("shap_contribs", [])

    if not shap_contribs:
        st.info("Không có dữ liệu SHAP.")
        return

    df = pd.DataFrame(shap_contribs)

    if "shap" in df.columns:
        df["abs_shap"] = df["shap"].abs()
        df = df.sort_values("abs_shap", ascending=False)

    st.dataframe(
        df[["feature", "value", "shap"]].head(15),
        use_container_width=True
    )



def generate_risk_explanation_report(raw_input, prediction, question_blocks=None):

    response = get_risk_explanation(
        raw_input=raw_input,
        prediction=prediction,
    )

    answer = response.get("report") or response.get("explanation")

    if not answer:
        raise RuntimeError(f"Không nhận được báo cáo giải thích từ credit API. Response: {response}")

    return {
        "status": "success",
        "report": str(answer).strip(),
        "used_llm": response.get("used_llm"),
        "fallback_used": response.get("fallback_used"),
        "raw_response": response,
    }


def render_risk_explanation_report(report, error=None, title="📝 Báo cáo giải thích rủi ro"):
    if title:
        st.markdown(f"### {title}")

    if error:
        st.warning(
            "Chưa tạo được báo cáo giải thích bằng LLM. "
            "Hệ thống vẫn hiển thị kết quả dự đoán và SHAP bên dưới."
        )

        with st.expander("Chi tiết lỗi tạo báo cáo", expanded=False):
            st.error(error)

        return

    if not report:
        st.info("Chưa có báo cáo giải thích rủi ro. Hãy bấm nút tạo báo cáo nếu muốn diễn giải.")
        return

    with st.container(border=True):
        st.markdown(report)


# =========================
# SHAP DASHBOARD HELPERS
# =========================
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


def is_zero_delinquency_feature(feature, value):
    value_float = _to_float(value)
    return feature in DELINQUENCY_HISTORY_FEATURES and value_float == 0.0


def format_feature_value(value):
    try:
        value_float = float(value)

        if abs(value_float) >= 1000:
            return f"{value_float:,.2f}"

        return round(value_float, 4)

    except Exception:
        return value


def shap_to_dataframe(pred):
    """
    Convert prediction['shap_contribs'] into a clean dataframe for dashboard rendering.

    Quy ước đang dùng trong CrediGuide:
    - SHAP âm: làm giảm khả năng phê duyệt, tức yếu tố bất lợi.
    - SHAP dương: hỗ trợ khả năng phê duyệt, tức yếu tố tích cực.
    """
    if not isinstance(pred, dict):
        return pd.DataFrame()

    shap_contribs = pred.get("shap_contribs", [])

    if not shap_contribs:
        return pd.DataFrame()

    df = pd.DataFrame(shap_contribs)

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
        q66 = float(df["abs_shap"].max()) if not df.empty else 0.0

    def impact_level(abs_shap):
        abs_shap = float(abs_shap)
        if abs_shap <= q33:
            return "Thấp"
        if abs_shap <= q66:
            return "Trung bình"
        return "Cao"

    df["impact_level"] = df["abs_shap"].apply(impact_level)

    return df.sort_values("abs_shap", ascending=False).reset_index(drop=True)


def render_shap_dashboard(pred, title="📊 Dashboard giải thích SHAP"):
    st.markdown(f"### {title}")
    st.caption(
        "Quy ước trong CrediGuide: SHAP âm là yếu tố bất lợi cho khả năng phê duyệt; "
        "SHAP dương là yếu tố hỗ trợ khả năng phê duyệt."
    )

    df = shap_to_dataframe(pred)

    if df.empty:
        st.warning("Prediction hiện tại chưa có shap_contribs nên chưa thể hiển thị dashboard.")
        return

    adverse = df[df["shap"] < 0].copy()
    positive = df[df["shap"] > 0].copy()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Tổng quan",
            "Yếu tố bất lợi",
            "Yếu tố tích cực",
            "Theo nhóm nghiệp vụ",
        ]
    )

    with tab1:
        c1, c2, c3 = st.columns(3)

        c1.metric("Số yếu tố bất lợi", len(adverse))
        c2.metric("Số yếu tố tích cực", len(positive))
        c3.metric("Tổng số feature", len(df))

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

        st.dataframe(display_df, use_container_width=True)

        chart_df = top_df[["feature_label", "shap"]].set_index("feature_label")
        st.bar_chart(chart_df)

    with tab2:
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

            st.dataframe(display_df, use_container_width=True)

            chart_df = adverse.head(10)[["feature_label", "shap"]].set_index("feature_label")
            st.bar_chart(chart_df)

            st.markdown("##### Nhận định nghiệp vụ")

            for _, row in adverse.head(5).iterrows():
                st.write(
                    f"- **{row['feature_label']}** thuộc nhóm **{row['feature_group']}** "
                    f"đang làm giảm khả năng phê duyệt với SHAP = `{row['shap']:.4f}`."
                )

    with tab3:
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

            st.dataframe(display_df, use_container_width=True)

            chart_df = positive.head(10)[["feature_label", "shap"]].set_index("feature_label")
            st.bar_chart(chart_df)

    with tab4:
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

        st.dataframe(display_df, use_container_width=True)

        chart_df = group_df.set_index("feature_group")[["total_shap"]]
        st.bar_chart(chart_df)


def render_shap_comparison(before, after):
    before_df = shap_to_dataframe(before)
    after_df = shap_to_dataframe(after)

    if before_df.empty or after_df.empty:
        return

    merged = before_df[
        ["feature", "feature_label", "feature_group", "value_display", "shap"]
    ].merge(
        after_df[["feature", "value_display", "shap"]],
        on="feature",
        how="inner",
        suffixes=("_before", "_after"),
    )

    if merged.empty:
        return

    merged["delta_shap"] = merged["shap_after"] - merged["shap_before"]
    merged["abs_delta_shap"] = merged["delta_shap"].abs()
    merged = merged.sort_values("abs_delta_shap", ascending=False)

    st.markdown("### So sánh SHAP trước / sau cập nhật")

    display_df = merged.head(10)[
        [
            "feature_label",
            "feature_group",
            "value_display_before",
            "value_display_after",
            "shap_before",
            "shap_after",
            "delta_shap",
        ]
    ].rename(
        columns={
            "feature_label": "Yếu tố",
            "feature_group": "Nhóm nghiệp vụ",
            "value_display_before": "Giá trị trước",
            "value_display_after": "Giá trị sau",
            "shap_before": "SHAP trước",
            "shap_after": "SHAP sau",
            "delta_shap": "Thay đổi SHAP",
        }
    )

    st.dataframe(display_df, use_container_width=True)

    chart_df = merged.head(10)[["feature_label", "delta_shap"]].set_index("feature_label")
    st.bar_chart(chart_df)

    st.markdown("#### Diễn giải thay đổi chính")

    for _, row in merged.head(5).iterrows():
        if row["delta_shap"] > 0:
            st.write(
                f"- **{row['feature_label']}** thay đổi theo hướng tích cực hơn cho khả năng phê duyệt: "
                f"`{row['shap_before']:.4f}` → `{row['shap_after']:.4f}`."
            )
        elif row["delta_shap"] < 0:
            st.write(
                f"- **{row['feature_label']}** thay đổi theo hướng bất lợi hơn cho khả năng phê duyệt: "
                f"`{row['shap_before']:.4f}` → `{row['shap_after']:.4f}`."
            )


# =========================
# MAIN
# =========================
init_state()

st.title("💳 CrediGuide - Credit Assessment")
st.caption(
    "Trang này dùng để nhập hồ sơ khách hàng, dự đoán rủi ro, giải thích SHAP "
    "và sinh câu hỏi thẩm định động."
)

left_col, right_col = st.columns([1, 1], gap="large")


# =========================
# LEFT: INPUT FORM
# =========================
with left_col:
    st.subheader("1. Nhập thông tin khách hàng")

    with st.form("raw_input_form"):
        raw_values = {}

        c1, c2 = st.columns(2)
        half = len(RAW_COLS) // 2

        default_values = {
            "RevolvingUtilizationOfUnsecuredLines": "0.45",
            "age": "35",
            "NumberOfTime30-59DaysPastDueNotWorse": "0",
            "DebtRatio": "0.35",
            "MonthlyIncome": "5000",
            "NumberOfOpenCreditLinesAndLoans": "8",
            "NumberOfTimes90DaysLate": "0",
            "NumberRealEstateLoansOrLines": "1",
            "NumberOfTime60-89DaysPastDueNotWorse": "0",
            "NumberOfDependents": "1",
        }

        for i, col in enumerate(RAW_COLS):
            target_col = c1 if i < half else c2

            with target_col:
                hint = " - có thể bỏ trống" if col in ALLOW_MISSING else ""
                raw_values[col] = st.text_input(
                    label=f"{col}{hint}",
                    value=default_values.get(col, "")
                )

        submitted = st.form_submit_button("Lưu thông tin hồ sơ", type="primary")

    if submitted:
        converted = {}
        errors = []

        for key, value in raw_values.items():
            allow_null = key in ALLOW_MISSING
            parsed = safe_float(value, allow_null=allow_null)

            if parsed is None and not allow_null:
                errors.append(key)
            else:
                converted[key] = parsed

        if errors:
            st.error(f"Các trường sau chưa hợp lệ: {errors}")
        else:
            st.session_state["raw_input"] = converted
            reset_result_state()
            st.success("Đã lưu thông tin hồ sơ.")

    if st.session_state["raw_input"]:
        with st.expander("Xem RAW input", expanded=False):
            st.json(st.session_state["raw_input"])

        if st.button("Chạy dự đoán rủi ro", type="primary"):
            try:
                # Reset báo cáo cũ để tránh hiển thị nhầm kết quả của lần dự đoán trước.
                st.session_state["risk_report"] = None
                st.session_state["risk_report_error"] = None
                st.session_state["updated_risk_report"] = None
                st.session_state["updated_risk_report_error"] = None

                pred = predict(st.session_state["raw_input"])
                st.session_state["prediction"] = pred

                qs_response = get_questions(
                    st.session_state["raw_input"],
                    pred.get("shap_contribs", [])
                )

                st.session_state["question_blocks"] = qs_response.get("questions", [])

                st.success(
                    "Đã chạy dự đoán và sinh câu hỏi thẩm định. "
                )

            except Exception as e:
                st.session_state["last_error"] = str(e)
                st.error(f"Lỗi khi gọi API dự đoán: {e}")


# =========================
# RIGHT: PREDICTION RESULT
# =========================
with right_col:
    st.subheader("2. Kết quả dự đoán")

    pred = st.session_state["prediction"]

    if not pred:
        st.info("Hãy nhập hồ sơ và bấm **Chạy dự đoán rủi ro**.")
    else:
        render_prediction_card("Kết quả ban đầu", pred)

        st.markdown("### 📝 Báo cáo giải thích rủi ro khách hàng")

        if st.button(
            "Tạo báo cáo giải thích",
            key="generate_initial_risk_report",
            type="secondary",
        ):
            with st.spinner("Đang tạo báo cáo giải thích rủi ro"):
                try:
                    report_result = generate_risk_explanation_report(
                        raw_input=st.session_state["raw_input"],
                        prediction=pred,
                        question_blocks=st.session_state["question_blocks"],
                    )
                    st.session_state["risk_report"] = report_result.get("report")
                    st.session_state["risk_report_error"] = None
                except Exception as report_error:
                    st.session_state["risk_report"] = None
                    st.session_state["risk_report_error"] = str(report_error)

        render_risk_explanation_report(
            st.session_state.get("risk_report"),
            error=st.session_state.get("risk_report_error"),
            title=""
        )

        with st.expander("Xem bảng SHAP", expanded=False):
            render_shap_table(pred)

        st.divider()

        render_shap_dashboard(
            pred,
            title="📊 Dashboard giải thích SHAP cho hồ sơ hiện tại"
        )


# =========================
# QUESTIONS
# =========================
st.markdown("---")
st.subheader("3. Câu hỏi thẩm định động")

question_blocks = st.session_state["question_blocks"]

if not question_blocks:
    st.info("Chưa có câu hỏi. Hãy chạy dự đoán trước.")
else:

    with st.form("question_form"):
        answers = {}

        for block_idx, block in enumerate(question_blocks, start=1):
            feature = block.get("feature")
            block_type = block.get("type")
            shap_value = float(block.get("shap", 0.0))
            questions = block.get("questions", [])

            answers.setdefault(feature, {})

            with st.expander(
                f"{block_idx}. {feature} | {block_type.upper()} | SHAP={shap_value:.4f}",
                expanded=block_idx <= 2
            ):
                if block_type == "adjustable":
                    st.info("Feature này có thể được cập nhật sau khi khách hàng trả lời.")
                else:
                    st.warning("Feature này chỉ dùng để xác minh/bổ sung ngữ cảnh, không cập nhật trực tiếp.")

                for q in questions:
                    qid = q.get("id")
                    qtype = q.get("type", "mcq")
                    question_text = q.get("question", "")

                    if qtype == "text":
                        text_value = st.text_area(
                            question_text,
                            key=f"text_{feature}_{qid}"
                        )
                        answers[feature][qid] = text_value

                    else:
                        options = q.get("options", [])
                        labels = [opt.get("label", f"Option {i}") for i, opt in enumerate(options)]

                        selected = st.radio(
                            question_text,
                            options=list(range(len(labels))),
                            format_func=lambda idx, labels=labels: labels[idx],
                            key=f"radio_{feature}_{qid}"
                        )

                        answers[feature][qid] = selected

        submitted_update = st.form_submit_button("Cập nhật hồ sơ và dự đoán lại", type="primary")

    if submitted_update:
        try:
            result = update(
                raw_input=st.session_state["raw_input"],
                answers=answers,
                shap_contribs=st.session_state["prediction"].get("shap_contribs", [])
            )

            st.session_state["answers"] = answers
            st.session_state["updated_raw"] = result.get("updated_raw")
            st.session_state["updated_prediction"] = result.get("prediction")
            st.session_state["explain"] = result.get("explain", [])

            # Reset báo cáo sau cập nhật. Chỉ tạo lại khi người dùng bấm nút.
            st.session_state["updated_risk_report"] = None
            st.session_state["updated_risk_report_error"] = None

            st.success(
                "Đã cập nhật hồ sơ và chạy lại mô hình. "
                "Nếu cần báo cáo giải thích SHAP sau cập nhật, hãy bấm nút tạo báo cáo."
            )

        except Exception as e:
            st.error(f"Lỗi khi cập nhật hồ sơ: {e}")


# =========================
# UPDATED RESULT
# =========================
if st.session_state["updated_prediction"]:
    st.markdown("---")
    st.subheader("4. Kết quả sau khi cập nhật")

    render_delta(
        st.session_state["prediction"],
        st.session_state["updated_prediction"]
    )

    render_prediction_card(
        "Kết quả sau cập nhật",
        st.session_state["updated_prediction"]
    )

    st.markdown("### 📝 Báo cáo giải thích rủi ro sau cập nhật")

    if st.button(
        "Tạo báo cáo giải thích",
        key="generate_updated_risk_report",
        type="secondary",
    ):
        with st.spinner("Đang tạo báo cáo giải thích rủi ro sau cập nhật..."):
            try:
                updated_report_result = generate_risk_explanation_report(
                    raw_input=st.session_state["updated_raw"],
                    prediction=st.session_state["updated_prediction"],
                    question_blocks=st.session_state["question_blocks"],
                )
                st.session_state["updated_risk_report"] = updated_report_result.get("report")
                st.session_state["updated_risk_report_error"] = None
            except Exception as report_error:
                st.session_state["updated_risk_report"] = None
                st.session_state["updated_risk_report_error"] = str(report_error)

    render_risk_explanation_report(
        st.session_state.get("updated_risk_report"),
        error=st.session_state.get("updated_risk_report_error"),
        title=""
    )

    if st.session_state["explain"]:
        st.markdown("### Giải thích thay đổi")
        for item in st.session_state["explain"]:
            st.write(f"- {item}")

    with st.expander("Xem bảng SHAP sau cập nhật", expanded=False):
        render_shap_table(st.session_state["updated_prediction"])

    st.divider()

    render_shap_dashboard(
        st.session_state["updated_prediction"],
        title="📊 Dashboard giải thích SHAP sau cập nhật"
    )

    render_shap_comparison(
        st.session_state["prediction"],
        st.session_state["updated_prediction"]
    )

    with st.expander("Xem RAW sau cập nhật", expanded=False):
        st.json(st.session_state["updated_raw"])

    # Lưu context cho dashboard tổng quan
    st.session_state["case_context"] = {
        "raw_input": st.session_state["raw_input"],
        "prediction": st.session_state["prediction"],
        "question_blocks": st.session_state["question_blocks"],
        "answers": st.session_state["answers"],
        "updated_raw": st.session_state["updated_raw"],
        "updated_prediction": st.session_state["updated_prediction"],
        "explain": st.session_state["explain"],
        "risk_report": st.session_state.get("risk_report"),
        "updated_risk_report": st.session_state.get("updated_risk_report"),
    }
elif st.session_state["prediction"]:
    # Lưu context ban đầu cho dashboard tổng quan
    st.session_state["case_context"] = {
        "raw_input": st.session_state["raw_input"],
        "prediction": st.session_state["prediction"],
        "question_blocks": st.session_state["question_blocks"],
        "risk_report": st.session_state.get("risk_report"),
    }
