# src/llm/remote_qwen_client.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import requests


@dataclass
class RemoteQwenConfig:
    base_url: str
    timeout: int = 120
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9

    system_prompt: str = (
        "Bạn là CrediGuide, trợ lý hỗ trợ cán bộ thẩm định tín dụng. "
        "Trả lời bằng tiếng Việt, rõ ràng, ngắn gọn, đúng nghiệp vụ. "
        "Chỉ sử dụng thông tin được cung cấp trong prompt. "
        "Nếu thiếu dữ liệu, hãy nói rõ là chưa đủ dữ liệu."
    )


class RemoteQwenClient:
    """
    Client ở máy local gọi Qwen server đang chạy trên Colab qua ngrok.
    """

    def __init__(self, config: RemoteQwenConfig):
        self.config = config
        self.base_url = self.config.base_url.rstrip("/")
    #Kiểm tra kết nối khi khởi tạo client
    def health(self) -> Dict[str, Any]:
        url = f"{self.base_url}/health"
        response = requests.get(
            url,
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        return response.json()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        url = f"{self.base_url}/generate"

        payload = {
            "prompt": prompt,
            "system_prompt": system_prompt or self.config.system_prompt,
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "temperature": (
                self.config.temperature
                if temperature is None
                else temperature
            ),
            "top_p": (
                self.config.top_p
                if top_p is None
                else top_p
            ),
        }

        response = requests.post(
            url,
            json=payload,
            timeout=self.config.timeout,
        )
        response.raise_for_status()

        data = response.json()
        return data.get("answer", "").strip()