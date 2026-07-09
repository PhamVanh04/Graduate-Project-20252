# frontend/pages/4_OCR_CCCD.py

import streamlit as st
import pandas as pd

# Ưu tiên dùng extract_cccd vì hàm này có fallback endpoint và header ngrok
from api_client import ocr_cccd


st.set_page_config(page_title="OCR CCCD", layout="wide")

# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 32px;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .sub-title {
            font-size: 16px;
            color: #6b7280;
            margin-bottom: 24px;
        }

        .info-card {
            padding: 18px 20px;
            border-radius: 14px;
            border: 1px solid #e5e7eb;
            background-color: #ffffff;
            box-shadow: 0 1px 4px rgba(0,0,0,0.04);
            margin-bottom: 12px;
        }

        .field-label {
            font-size: 13px;
            color: #6b7280;
            margin-bottom: 4px;
        }

        .field-value {
            font-size: 18px;
            font-weight: 650;
            color: #111827;
            word-break: break-word;
        }

        .small-note {
            font-size: 13px;
            color: #6b7280;
        }

        .success-box {
            padding: 14px 16px;
            border-radius: 12px;
            background-color: #ecfdf5;
            border: 1px solid #a7f3d0;
            color: #065f46;
            margin-bottom: 16px;
        }

        .warning-box {
            padding: 14px 16px;
            border-radius: 12px;
            background-color: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            margin-bottom: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def safe_conf(value):
    try:
        return float(value)
    except Exception:
        return None


def mask_id(id_text: str) -> str:
    if not id_text:
        return ""
    id_text = str(id_text)
    if len(id_text) <= 4:
        return id_text
    return id_text[:3] + "*" * (len(id_text) - 6) + id_text[-3:]


def parse_ocr_result(result: dict):
    """
    Chuyển response OCR dạng:
        {"data": [{"label": "...", "text": "...", "confidence": ...}, ...]}
    thành:
        extracted: dict[label] = text
        confidences: dict[label] = confidence
    """
    items = result.get("data", [])
    extracted = {}
    confidences = {}

    for item in items:
        label = item.get("label")
        text = item.get("text")
        confidence = safe_conf(item.get("confidence"))

        if not label:
            continue

        extracted[label] = text or ""
        confidences[label] = confidence

    # Ghép nơi thường trú nếu OCR tách nhiều dòng
    current_parts = []
    for key in ["current_place", "current_place1", "current_place2", "current_place3"]:
        value = extracted.get(key)
        if value and value not in current_parts:
            current_parts.append(value)

    if current_parts:
        extracted["current_place_full"] = ", ".join(current_parts)

    return extracted, confidences


def get_conf(confidences: dict, key: str):
    conf = confidences.get(key)
    if conf is None:
        return "N/A"
    return f"{conf:.3f}"


def info_card(label: str, value: str, confidence: str = "N/A"):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="field-label">{label}</div>
            <div class="field-value">{value if value else "—"}</div>
            <div class="small-note">Độ tin cậy: {confidence}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_display_table(result: dict):
    rows = []

    for item in result.get("data", []):
        rows.append(
            {
                "Trường": item.get("label", ""),
                "Giá trị OCR": item.get("text", ""),
                "Độ tin cậy": round(float(item.get("confidence", 0)), 3)
                if item.get("confidence") is not None
                else None,
            }
        )

    return pd.DataFrame(rows)


def build_debug_result_without_base64(result: dict):
    """
    Tạo bản raw JSON nhẹ hơn, bỏ crop_base64 và processed_base64.
    """
    clean_result = dict(result)
    clean_items = []

    for item in result.get("data", []):
        clean_item = {
            key: value
            for key, value in item.items()
            if key not in {"crop_base64", "processed_base64"}
        }
        clean_items.append(clean_item)

    clean_result["data"] = clean_items
    return clean_result


# ============================================================
# UI
# ============================================================

st.markdown(
    """
    <div class="main-title">OCR CCCD - Trích xuất thông tin định danh</div>
    <div class="sub-title">
        Tải ảnh CCCD để hệ thống tự động nhận diện các trường như số CCCD, họ tên,
        ngày sinh, giới tính, quốc tịch, quê quán và nơi thường trú.
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1, 1.25])

with left_col:
    st.subheader("1. Tải ảnh CCCD")

    uploaded_file = st.file_uploader(
        "Chọn ảnh CCCD",
        type=["jpg", "jpeg", "png"],
        help="Nên dùng ảnh rõ nét, đủ sáng, không bị cắt mất cạnh thẻ.",
    )

    if uploaded_file is not None:
        st.image(
            uploaded_file,
            caption="Ảnh CCCD đã upload",
            use_column_width=True,
        )

        run_ocr = st.button(
            "Chạy OCR CCCD",
            type="primary",
            use_container_width=True,
        )
    else:
        run_ocr = False
        st.info("Vui lòng upload ảnh CCCD để bắt đầu OCR.")

with right_col:
    st.subheader("2. Kết quả trích xuất")

    if "ocr_result" not in st.session_state:
        st.session_state["ocr_result"] = None

    if uploaded_file is not None and run_ocr:
        try:
            with st.spinner("Đang xử lý OCR CCCD..."):
                result = ocr_cccd(uploaded_file)

            st.session_state["ocr_result"] = result

        except Exception as e:
            st.session_state["ocr_result"] = None
            st.error(f"Lỗi OCR: {e}")

    result = st.session_state.get("ocr_result")

    if result is None:
        st.markdown(
            """
            <div class="info-card">
                <div class="field-label">Trạng thái</div>
                <div class="field-value">Chưa có kết quả OCR</div>
                <div class="small-note">
                    Sau khi upload ảnh, nhấn nút Chạy OCR CCCD để xem kết quả.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        extracted, confidences = parse_ocr_result(result)

        data_items = result.get("data", [])
        conf_values = [
            safe_conf(item.get("confidence"))
            for item in data_items
            if safe_conf(item.get("confidence")) is not None
        ]

        avg_conf = sum(conf_values) / len(conf_values) if conf_values else 0
        low_conf_items = [
            item
            for item in data_items
            if safe_conf(item.get("confidence")) is not None
            and safe_conf(item.get("confidence")) < 0.80
        ]

        st.markdown(
            f"""
            <div class="success-box">
                OCR hoàn tất. Hệ thống đã trích xuất được
                <b>{len(data_items)}</b> trường thông tin.
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            st.metric("Số trường nhận diện", len(data_items))

        with metric_col2:
            st.metric("Confidence trung bình", f"{avg_conf:.3f}")

        with metric_col3:
            st.metric("Trường cần kiểm tra", len(low_conf_items))

        if low_conf_items:
            low_labels = ", ".join(
                [
                    str(item.get("label"))
                    for item in low_conf_items
                    if item.get("label")
                ]
            )
            st.markdown(
                f"""
                <div class="warning-box">
                    Một số trường có độ tin cậy thấp, nên kiểm tra lại thủ công:
                    <b>{low_labels}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        hide_id = st.checkbox(
            "Ẩn bớt số CCCD khi hiển thị",
            value=False,
        )

        id_value = extracted.get("id", "")
        if hide_id:
            id_value = mask_id(id_value)

        card_col1, card_col2 = st.columns(2)

        with card_col1:
            info_card(
                "Số CCCD",
                id_value,
                get_conf(confidences, "id"),
            )
            info_card(
                "Họ và tên",
                extracted.get("name", ""),
                get_conf(confidences, "name"),
            )
            info_card(
                "Ngày sinh",
                extracted.get("dob", ""),
                get_conf(confidences, "dob"),
            )
            info_card(
                "Giới tính",
                extracted.get("gender", ""),
                get_conf(confidences, "gender"),
            )

        with card_col2:
            info_card(
                "Quốc tịch",
                extracted.get("nationality", ""),
                get_conf(confidences, "nationality"),
            )
            info_card(
                "Quê quán",
                extracted.get("origin_place", ""),
                get_conf(confidences, "origin_place"),
            )
            info_card(
                "Nơi thường trú",
                extracted.get("current_place_full", ""),
                get_conf(confidences, "current_place"),
            )

        st.divider()

        st.subheader("3. Kiểm tra và hiệu chỉnh thông tin")

        editable_info = {
            "id": extracted.get("id", ""),
            "name": extracted.get("name", ""),
            "dob": extracted.get("dob", ""),
            "gender": extracted.get("gender", ""),
            "nationality": extracted.get("nationality", ""),
            "origin_place": extracted.get("origin_place", ""),
            "current_place": extracted.get("current_place_full", ""),
        }

        edited_col1, edited_col2 = st.columns(2)

        with edited_col1:
            edited_info = {}
            edited_info["id"] = st.text_input("Số CCCD", value=editable_info["id"])
            edited_info["name"] = st.text_input("Họ và tên", value=editable_info["name"])
            edited_info["dob"] = st.text_input("Ngày sinh", value=editable_info["dob"])
            edited_info["gender"] = st.text_input("Giới tính", value=editable_info["gender"])

        with edited_col2:
            edited_info["nationality"] = st.text_input(
                "Quốc tịch",
                value=editable_info["nationality"],
            )
            edited_info["origin_place"] = st.text_area(
                "Quê quán",
                value=editable_info["origin_place"],
                height=90,
            )
            edited_info["current_place"] = st.text_area(
                "Nơi thường trú",
                value=editable_info["current_place"],
                height=90,
            )

        if st.button("Lưu thông tin CCCD vào phiên làm việc", use_container_width=True):
            st.session_state["cccd_info"] = edited_info
            st.success("Đã lưu thông tin CCCD vào session_state['cccd_info'].")

        with st.expander("Bảng chi tiết các trường OCR", expanded=False):
            df = build_display_table(result)
            st.dataframe(df, use_container_width=True, hide_index=True)

        with st.expander("Debug crop ảnh OCR", expanded=False):
            for item in result.get("data", []):
                label = item.get("label", "")
                text = item.get("text", "")
                conf = safe_conf(item.get("confidence"))

                st.markdown(
                    f"**{label}**: {text} "
                    f"`conf={conf:.3f}`" if conf is not None else f"**{label}**: {text}"
                )

                if item.get("crop_base64"):
                    st.image(
                        f"data:image/jpeg;base64,{item['crop_base64']}",
                        caption=label,
                        use_column_width=True,
                    )

        with st.expander("Raw JSON không gồm base64", expanded=False):
            st.json(build_debug_result_without_base64(result))