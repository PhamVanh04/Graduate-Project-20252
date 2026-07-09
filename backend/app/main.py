from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# PATH SETUP
# ============================================================

APP_DIR = Path(__file__).resolve().parent              # backend/app
BACKEND_DIR = APP_DIR.parent                           # backend
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# IMPORT CREDIT ROUTER
# ============================================================

credit_router = None
credit_router_error: Optional[str] = None

try:
    from app.api.credit_routes import router as credit_router
except Exception as e:
    credit_router_error = f"{type(e).__name__}: {e}"
    logger.exception("Không import được credit_router: %s", e)


# ============================================================
# IMPORT CHAT ROUTER
# ============================================================

chat_router = None
chat_router_error: Optional[str] = None

try:
    from app.api.chat_routes import router as chat_router
except Exception as e:
    chat_router_error = f"{type(e).__name__}: {e}"
    logger.exception("Không import được chat_router: %s", e)


# ============================================================
# FALLBACK CHAT ROUTER
# ============================================================

def build_fallback_chat_router(import_error: Optional[str]) -> APIRouter:
    """
    Router dự phòng để /api/chat/ask không bị 404 nếu chat_routes.py import lỗi.

    Nhờ vậy frontend sẽ nhận lỗi rõ ràng hơn thay vì Not Found.
    """
    router = APIRouter()

    @router.get("/health")
    def chat_health_check():
        return {
            "status": "error",
            "module": "chat",
            "ready": False,
            "reason": "chat_routes import failed",
            "import_error": import_error,
        }

    @router.post("/ask")
    def ask_chatbot_fallback(payload: Dict[str, Any]):
        raise HTTPException(
            status_code=500,
            detail=(
                "Chat router chưa khởi tạo được. "
                "Nguyên nhân thường nằm ở app.services.agent_service, "
                "app.agents.rag_agent, app.tools.retrieval_tools hoặc import cũ src/config. "
                f"Chi tiết import_error: {import_error}"
            ),
        )

    return router


if chat_router is None:
    chat_router = build_fallback_chat_router(chat_router_error)


# ============================================================
# IMPORT LEGACY CREDIT SERVICES
# ============================================================

RawInput = None
PredictionResponse = None
QuestionRequest = None
QuestionResponse = None
UpdateRequest = None
UpdateResponse = None

try:
    from app.schemas.schema import (
        RawInput,
        PredictionResponse,
        QuestionRequest,
        QuestionResponse,
        UpdateRequest,
        UpdateResponse,
    )
except Exception as e:
    logger.exception("Không import được schemas từ app.schemas.schema: %s", e)

run_prediction = None
generate = None
update_and_predict = None
generate_questions = None

try:
    from app.credit_model.predictor_service import run_prediction
except Exception as e:
    logger.exception("Không import được run_prediction: %s", e)

try:
    from app.services.question_service import generate
except Exception as e:
    logger.exception("Không import được question_service.generate: %s", e)

try:
    from app.services.pipeline_service import update_and_predict
except Exception as e:
    logger.exception("Không import được update_and_predict: %s", e)

try:
    from app.question_engine.main_engine import generate_questions
except Exception as e:
    logger.exception("Không import được generate_questions: %s", e)


# ============================================================
# OCR ENGINE INIT
# ============================================================

ocr_engine = None


def build_vocab_chars():
    """
    Vocabulary cho CRNN.
    """
    idx_to_char = {
        0: '-', 1: ' ', 2: "'", 3: '(', 4: ')', 5: ',', 6: '.', 7: '/',
        8: '0', 9: '1', 10: '2', 11: '3', 12: '4', 13: '5', 14: '6',
        15: '7', 16: '8', 17: '9', 18: ':', 19: ';',
        20: 'A', 21: 'B', 22: 'C', 23: 'D', 24: 'E', 25: 'F',
        26: 'G', 27: 'H', 28: 'I', 29: 'J', 30: 'K', 31: 'L',
        32: 'M', 33: 'N', 34: 'O', 35: 'P', 36: 'Q', 37: 'R',
        38: 'S', 39: 'T', 40: 'U', 41: 'V', 42: 'W', 43: 'X',
        44: 'Y', 45: 'Z',
        46: 'a', 47: 'b', 48: 'c', 49: 'd', 50: 'e', 51: 'f',
        52: 'g', 53: 'h', 54: 'i', 55: 'j', 56: 'k', 57: 'l',
        58: 'm', 59: 'n', 60: 'o', 61: 'p', 62: 'q', 63: 'r',
        64: 's', 65: 't', 66: 'u', 67: 'v', 68: 'w', 69: 'x',
        70: 'y', 71: 'z',
        72: 'À', 73: 'Á', 74: 'Â', 75: 'Ã',
        76: 'È', 77: 'É', 78: 'Ê',
        79: 'Ì', 80: 'Í',
        81: 'Ò', 82: 'Ó', 83: 'Ô', 84: 'Õ',
        85: 'Ù', 86: 'Ú', 87: 'Ý',
        88: 'à', 89: 'á', 90: 'â', 91: 'ã',
        92: 'è', 93: 'é', 94: 'ê',
        95: 'ì', 96: 'í',
        97: 'ò', 98: 'ó', 99: 'ô', 100: 'õ',
        101: 'ù', 102: 'ú', 103: 'ý',
        104: 'Ă', 105: 'ă', 106: 'Đ', 107: 'đ',
        108: 'Ĩ', 109: 'ĩ', 110: 'Ũ', 111: 'ũ',
        112: 'Ơ', 113: 'ơ', 114: 'Ư', 115: 'ư',
        116: 'Ạ', 117: 'ạ', 118: 'Ả', 119: 'ả',
        120: 'Ấ', 121: 'ấ', 122: 'Ầ', 123: 'ầ',
        124: 'Ẩ', 125: 'ẩ', 126: 'Ẫ', 127: 'ẫ',
        128: 'Ậ', 129: 'ậ',
        130: 'Ắ', 131: 'ắ', 132: 'Ằ', 133: 'ằ',
        134: 'Ẳ', 135: 'ẳ', 136: 'Ẵ', 137: 'ẵ',
        138: 'Ặ', 139: 'ặ',
        140: 'Ẹ', 141: 'ẹ', 142: 'Ẻ', 143: 'ẻ',
        144: 'Ẽ', 145: 'ẽ',
        146: 'Ế', 147: 'ế', 148: 'Ề', 149: 'ề',
        150: 'Ể', 151: 'ể', 152: 'Ễ', 153: 'ễ',
        154: 'Ệ', 155: 'ệ',
        156: 'Ỉ', 157: 'ỉ', 158: 'Ị', 159: 'ị',
        160: 'Ọ', 161: 'ọ', 162: 'Ỏ', 163: 'ỏ',
        164: 'Ố', 165: 'ố', 166: 'Ồ', 167: 'ồ',
        168: 'Ổ', 169: 'ổ', 170: 'Ỗ', 171: 'ỗ',
        172: 'Ộ', 173: 'ộ',
        174: 'Ớ', 175: 'ớ', 176: 'Ờ', 177: 'ờ',
        178: 'Ở', 179: 'ở', 180: 'Ỡ', 181: 'ỡ',
        182: 'Ợ', 183: 'ợ',
        184: 'Ụ', 185: 'ụ', 186: 'Ủ', 187: 'ủ',
        188: 'Ứ', 189: 'ứ', 190: 'Ừ', 191: 'ừ',
        192: 'Ử', 193: 'ử', 194: 'Ữ', 195: 'ữ',
        196: 'Ự', 197: 'ự',
        198: 'Ỳ', 199: 'ỳ', 200: 'Ỵ', 201: 'ỵ',
        202: 'Ỷ', 203: 'ỷ', 204: 'Ỹ', 205: 'ỹ',
    }

    vocab_chars = [idx_to_char[k] for k in sorted(idx_to_char.keys())]
    vocab_chars.append("-")
    return vocab_chars


def init_ocr_engine():
    """
    Khởi tạo OCR engine một lần khi start server.
    Nếu chưa có ocr_engine.py thì bỏ qua, không làm backend crash.
    """
    yolo_path = ARTIFACTS_DIR / "best_yolo11m_cccd.pt"

    crnn_candidates = [
        ARTIFACTS_DIR / "crnn_model_epoch_41.pth",
        ARTIFACTS_DIR / "crnn_model_epoch_38.pth",
    ]

    crnn_path = None
    for candidate in crnn_candidates:
        if candidate.exists():
            crnn_path = candidate
            break

    if not yolo_path.exists():
        logger.warning("Không tìm thấy YOLO OCR model: %s", yolo_path)
        return None

    if crnn_path is None:
        logger.warning(
            "Không tìm thấy CRNN OCR model. Đã thử: %s",
            [str(p) for p in crnn_candidates],
        )
        return None

    try:
        try:
            from app.ocr.ocr_engine import CreditGuideEngine
        except Exception:
            from ocr.ocr_engine import CreditGuideEngine

        engine = CreditGuideEngine(
            yolo_path=str(yolo_path),
            crnn_path=str(crnn_path),
            vocab_chars=build_vocab_chars(),
        )

        logger.info("Đã nạp OCR Engine thành công.")
        logger.info("YOLO path: %s", yolo_path)
        logger.info("CRNN path: %s", crnn_path)

        return engine

    except Exception as e:
        logger.exception("Lỗi khi khởi tạo OCR Engine: %s", e)
        return None


# ============================================================
# APP INIT
# ============================================================

app = FastAPI(
    title="CrediGuide Unified API",
    description=(
        "Backend thống nhất cho Credit Assessment, Dynamic Questioning, "
        "Agentic RAG Chatbot và OCR CCCD."
    ),
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup_event():
    global ocr_engine

    logger.info("Starting CrediGuide backend...")
    logger.info("Backend dir: %s", BACKEND_DIR)
    logger.info("Artifacts dir: %s", ARTIFACTS_DIR)
    logger.info("Credit router ready: %s", credit_router is not None)
    logger.info("Chat router ready: %s", chat_router_error is None)

    if chat_router_error:
        logger.error("Chat router import error: %s", chat_router_error)

    ocr_engine = init_ocr_engine()

    if ocr_engine is None:
        logger.warning("OCR Engine chưa sẵn sàng. Các API OCR sẽ trả lỗi 503.")
    else:
        logger.info("OCR Engine ready.")


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def root():
    return {
        "service": "CrediGuide Unified API",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "crediguide-backend",
        "modules": {
            "credit_router": credit_router is not None,
            "chat_router": chat_router_error is None,
            "ocr_engine": ocr_engine is not None,
        },
        "errors": {
            "credit_router_error": credit_router_error,
            "chat_router_error": chat_router_error,
        },
    }


# ============================================================
# INCLUDE ROUTERS
# ============================================================

if credit_router is not None:
    app.include_router(
        credit_router,
        prefix="/api/credit",
        tags=["Credit Assessment"],
    )
else:
    logger.error("credit_router is None. /api/credit routes will not be available.")

# Luôn include chat_router.
# Nếu import chat_routes.py lỗi, chat_router là fallback router.
app.include_router(
    chat_router,
    prefix="/api/chat",
    tags=["Agentic RAG Chatbot"],
)


# ============================================================
# OCR ENDPOINTS
# ============================================================

async def _run_ocr_from_upload(file: UploadFile) -> Dict[str, Any]:
    if ocr_engine is None:
        raise HTTPException(
            status_code=503,
            detail="Hệ thống OCR chưa sẵn sàng. Kiểm tra model YOLO/CRNN trong thư mục artifacts.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="File ảnh rỗng.",
        )

    nparr = np.frombuffer(contents, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_cv2 is None:
        raise HTTPException(
            status_code=400,
            detail="Không đọc được ảnh. Hãy kiểm tra định dạng file.",
        )

    temp_path: Optional[str] = None

    try:
        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name

        cv2.imwrite(temp_path, img_cv2)

        results = ocr_engine.extract_information(temp_path)

        return {
            "data": results,
            "system_info": {
                "device_used": str(getattr(ocr_engine, "device", "unknown")),
                "filename": file.filename,
            },
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("OCR failed")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi xử lý OCR: {type(e).__name__}: {e}",
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                logger.warning("Không xóa được temp file OCR: %s", temp_path)


@app.post("/api/ocr/cccd")
async def ocr_cccd_api(file: UploadFile = File(...)):
    return await _run_ocr_from_upload(file)


@app.post("/ocr/cccd")
async def ocr_cccd_legacy_api(file: UploadFile = File(...)):
    return await _run_ocr_from_upload(file)


@app.post("/ocr/predict")
async def predict_ocr_api(file: UploadFile = File(...)):
    return await _run_ocr_from_upload(file)

