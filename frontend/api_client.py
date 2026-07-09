from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


def _load_env() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()


BASE_URL = (
    os.getenv("API_BASE_URL")
    or os.getenv("BASE_URL")
    or "http://127.0.0.1:8000"
).rstrip("/")

DEFAULT_TIMEOUT = int(os.getenv("API_TIMEOUT", "90"))


def get_base_url() -> str:
    return BASE_URL


def _headers() -> Dict[str, str]:
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true",
    }


def _upload_headers() -> Dict[str, str]:
    return {
        "Accept": "application/json",
        "ngrok-skip-browser-warning": "true",
    }


def _error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        detail = data.get("detail") if isinstance(data, dict) else data
        return str(detail)
    except ValueError:
        return response.text[:1000]


def _request_json(
    method: str,
    endpoint: str,
    *,
    payload: Optional[Dict[str, Any]] = None,
    files: Optional[Dict[str, Any]] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Any:
    url = f"{BASE_URL}{endpoint}"

    try:
        response = requests.request(
            method=method,
            url=url,
            json=payload,
            files=files,
            headers=_upload_headers() if files else _headers(),
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Không kết nối được backend {endpoint}: {exc}") from exc

    if not response.ok:
        raise RuntimeError(
            f"Backend lỗi {response.status_code} tại {endpoint}: "
            f"{_error_detail(response)}"
        )

    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError(f"Backend {endpoint} không trả về JSON hợp lệ.") from exc


def _get(endpoint: str, timeout: int = DEFAULT_TIMEOUT) -> Any:
    return _request_json("GET", endpoint, timeout=timeout)


def _post(
    endpoint: str,
    payload: Dict[str, Any],
    timeout: int = DEFAULT_TIMEOUT,
) -> Any:
    return _request_json("POST", endpoint, payload=payload, timeout=timeout)


def health_check() -> Dict[str, Any]:
    try:
        return _get("/health", timeout=10)
    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc),
            "base_url": BASE_URL,
        }


def predict(raw_input: Dict[str, Any]) -> Dict[str, Any]:
    return _post("/api/credit/predict", raw_input)


def get_questions(
    raw_input: Dict[str, Any],
    shap_contribs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return _post(
        "/api/credit/questions",
        {
            "raw_input": raw_input,
            "shap_contribs": shap_contribs,
        },
    )


def update(
    raw_input: Dict[str, Any],
    answers: Dict[str, Dict[str, Any]],
    shap_contribs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return _post(
        "/api/credit/update",
        {
            "raw_input": raw_input,
            "answers": answers,
            "shap_contribs": shap_contribs,
        },
    )


def get_risk_explanation(
    raw_input: Dict[str, Any],
    prediction: Dict[str, Any],
) -> Dict[str, Any]:
    return _post(
        "/api/credit/risk-explanation",
        {
            "raw_input": raw_input,
            "prediction": prediction,
        },
        timeout=180,
    )


def chat_ask(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    return _post(
        "/api/chat/ask",
        {
            "question": question,
            "chat_history": chat_history or [],
            "top_k": top_k,
        },
        timeout=180,
    )


def extract_cccd(image_file) -> Dict[str, Any]:
    files = {
        "file": (
            image_file.name,
            image_file.getvalue(),
            image_file.type or "application/octet-stream",
        )
    }
    return _request_json(
        "POST",
        "/api/ocr/cccd",
        files=files,
        timeout=180,
    )


def ocr_cccd(image_file) -> Dict[str, Any]:
    return extract_cccd(image_file)
