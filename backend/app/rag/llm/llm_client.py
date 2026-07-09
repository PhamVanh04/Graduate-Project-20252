# src/llm/qwen_client.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import torch


@dataclass
class QwenClientConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    device: str = "auto"  # "auto", "cpu", "cuda"
    torch_dtype: str = "auto"  # "auto", "float16", "bfloat16", "float32"

    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.05

    system_prompt: str = (
        "Bạn là CrediGuide, trợ lý hỗ trợ cán bộ thẩm định tín dụng. "
        "Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng, đúng nghiệp vụ. "
        "Chỉ sử dụng thông tin được cung cấp trong prompt. "
        "Nếu thiếu dữ liệu, hãy nói rõ là chưa đủ dữ liệu."
    )


def _resolve_dtype(dtype_name: str):
    dtype_name = (dtype_name or "auto").lower()

    if dtype_name == "float16":
        return torch.float16

    if dtype_name == "bfloat16":
        return torch.bfloat16

    if dtype_name == "float32":
        return torch.float32

    return "auto"


class QwenLLMClient:
    """
    Local LLM client cho Qwen2.5-3B-Instruct.

    Dùng với AgentService:
        qwen = QwenLLMClient()
        service = AgentService(
            AgentServiceConfig(use_llm_final_answer=True),
            llm_generate=qwen.generate
        )
    """

    def __init__(self, config: Optional[QwenClientConfig] = None):
        self.config = config or QwenClientConfig()
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Bạn chưa cài transformers. Hãy chạy: "
                "pip install transformers accelerate torch sentencepiece"
            ) from e

        dtype = _resolve_dtype(self.config.torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
        )

        kwargs = {
            "trust_remote_code": True,
        }

        if self.config.device == "auto":
            kwargs["device_map"] = "auto"
        elif self.config.device == "cuda":
            kwargs["device_map"] = "cuda"
        elif self.config.device == "cpu":
            kwargs["device_map"] = "cpu"
        else:
            kwargs["device_map"] = self.config.device

        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        else:
            kwargs["torch_dtype"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **kwargs,
        )

        self.model.eval()

    def build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": system_prompt or self.config.system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """
        Sinh câu trả lời từ prompt.
        """
        if not prompt or not str(prompt).strip():
            return ""

        messages = self.build_messages(
            prompt=str(prompt),
            system_prompt=system_prompt,
        )

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            [text],
            return_tensors="pt",
        )

        model_device = next(self.model.parameters()).device
        inputs = {
            k: v.to(model_device)
            for k, v in inputs.items()
        }

        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "top_p": top_p if top_p is not None else self.config.top_p,
            "repetition_penalty": self.config.repetition_penalty,
            "do_sample": (temperature if temperature is not None else self.config.temperature) > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

        output_ids = self.model.generate(
            **inputs,
            **gen_kwargs,
        )

        generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]

        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        return answer.strip()


_DEFAULT_QWEN_CLIENT: Optional[QwenLLMClient] = None


def get_qwen_client(
    config: Optional[QwenClientConfig] = None,
    force_reload: bool = False,
) -> QwenLLMClient:
    global _DEFAULT_QWEN_CLIENT

    if _DEFAULT_QWEN_CLIENT is None or force_reload:
        _DEFAULT_QWEN_CLIENT = QwenLLMClient(config=config)

    return _DEFAULT_QWEN_CLIENT


def qwen_generate(prompt: str) -> str:
    return get_qwen_client().generate(prompt)