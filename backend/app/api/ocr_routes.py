# backend/app/api/ocr_routes.py

from fastapi import APIRouter, UploadFile, File
from app.services.ocr_service import run_cccd_ocr

router = APIRouter(prefix="/ocr", tags=["OCR"])


@router.post("/cccd")
async def ocr_cccd(file: UploadFile = File(...)):
    return await run_cccd_ocr(file)