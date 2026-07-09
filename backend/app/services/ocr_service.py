# backend/app/services/ocr_service.py

from pathlib import Path
import os
import tempfile
import cv2
import numpy as np
from fastapi import UploadFile, HTTPException

from app.ocr.ocr_engine import CreditGuideEngine


BASE_DIR = Path(__file__).resolve().parents[2]  # backend/app/services -> backend
ARTIFACT_DIR = BASE_DIR.parent / "artifacts" / "ocr"

YOLO_PATH = ARTIFACT_DIR / "best_yolo11m_cccd.pt"
CRNN_PATH = ARTIFACT_DIR / "crnn_model_epoch_41.pth"


ocr_engine = None


def load_ocr_engine():
    global ocr_engine

    if ocr_engine is not None:
        return ocr_engine

    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy YOLO weight: {YOLO_PATH}")

    if not CRNN_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy CRNN weight: {CRNN_PATH}")

    ocr_engine = CreditGuideEngine(
        yolo_path=str(YOLO_PATH),
        crnn_path=str(CRNN_PATH),
    )

    return ocr_engine


async def run_cccd_ocr(file: UploadFile):
    engine = load_ocr_engine()

    if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
        raise HTTPException(
            status_code=400,
            detail="File phải là ảnh JPG hoặc PNG."
        )

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_cv2 is None:
        raise HTTPException(
            status_code=400,
            detail="Không đọc được ảnh CCCD."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            temp_path = tmp.name
            cv2.imwrite(temp_path, img_cv2)

        results = engine.extract_information(temp_path)

        return {
            "data": results,
            "device": str(engine.device)
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)