"""DeepSeek 对话客户端（OpenAI 兼容协议，同步调用，必须解析真实 usage 用于成本核算）。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx
from openai import OpenAI
from pydantic import BaseModel

from app.core.config import Settings

logger = logging.getLogger(__name__)


class ChatResult(BaseModel):
    """单次非流式对话结果与真实 Token 用量。"""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class BaseChatClient(ABC):
    """对话模型抽象基类：管线只依赖此接口，离线测试注入 Fake 实现。"""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> ChatResult:
        """执行一次非流式对话；网络 / 鉴权等不可恢复错误直接抛出，由管线记录 error_type。"""
        raise NotImplementedError


class DeepSeekChatClient(BaseChatClient):
    """基于官方 openai SDK 的 DeepSeek 适配器（SDK 内置对 408/429/5xx 的退避重试）。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            # 构造阶段立即失败，避免请求时才收到隐晦的 401
            raise EnvironmentError("缺少 DEEPSEEK_API_KEY，请在本地 .env 中配置（参考 .env.example）")
        self.model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_sec,
            max_retries=max_retries,
            http_client=http_client,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> DeepSeekChatClient:
        return cls(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.deepseek_model,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.http_max_retries,
        )

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> ChatResult:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = resp.usage
        if usage is None:
            # 极少数兼容厂商不返回 usage：显式告警，成本记录将被低估
            logger.warning("DeepSeek 响应未包含 usage 字段，本次 Token 成本按 0 记录")
            return ChatResult(text=text, model=resp.model or self.model)
        return ChatResult(
            text=text,
            prompt_tokens=int(usage.prompt_tokens or 0),
            completion_tokens=int(usage.completion_tokens or 0),
            model=resp.model or self.model,
        )
