"""硅基流动 BAAI/bge-m3 在线向量客户端（分批 + 仅对可恢复错误指数退避重试 + 统计 embed_tokens）。"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel

from app.core.config import Settings

logger = logging.getLogger(__name__)

# 仅限流与服务端错误值得重试；400/401/403 等参数或鉴权错误重试无意义，立即抛出
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class EmbeddingError(RuntimeError):
    """重试耗尽或响应结构非法。"""


class EmbeddingResult(BaseModel):
    vectors: list[list[float]]
    embed_tokens: int = 0


class BaseEmbeddingClient(ABC):
    """向量模型抽象基类：建索引与查询共用，离线测试注入确定性 Fake 实现。"""

    model_id: str = "base"

    @abstractmethod
    def embed(self, texts: list[str]) -> EmbeddingResult:
        """返回与输入等长、顺序一致的向量列表。"""
        raise NotImplementedError


class SiliconFlowEmbeddingClient(BaseEmbeddingClient):
    """OpenAI 兼容 /embeddings 接口的同步客户端。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.siliconflow.cn/v1",
        model: str = "BAAI/bge-m3",
        batch_size: int = 10,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        backoff_sec: float = 0.8,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise EnvironmentError("缺少 EMBEDDING_API_KEY，请在本地 .env 中配置（参考 .env.example）")
        if batch_size < 1:
            raise ValueError("batch_size 必须 >= 1")
        self.model_id = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_sec = backoff_sec
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_sec,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> SiliconFlowEmbeddingClient:
        return cls(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            timeout_sec=settings.embedding_timeout_sec,
            max_retries=settings.http_max_retries,
        )

    def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post("/embeddings", json=payload)
            except httpx.TransportError as exc:  # 含超时、连接失败
                last_exc = exc
            else:
                if resp.status_code not in _RETRYABLE_STATUS:
                    resp.raise_for_status()  # 4xx 直接抛出，不重试
                    return resp.json()
                last_exc = httpx.HTTPStatusError(
                    f"Embedding 服务返回 {resp.status_code}", request=resp.request, response=resp
                )
            if attempt < self.max_retries:
                wait = self.backoff_sec * (2**attempt)
                logger.warning("Embedding 第 %d 次请求失败（%s），%.1fs 后重试", attempt + 1, last_exc, wait)
                time.sleep(wait)
        raise EmbeddingError(f"Embedding 请求重试 {self.max_retries} 次后仍失败") from last_exc

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors: list[list[float]] = []
        total_tokens = 0
        for start in range(0, len(texts), self.batch_size):
            # 空字符串会被接口拒绝，用单空格占位保证输入输出等长
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            data = self._post_with_retry({"model": self.model_id, "input": batch, "encoding_format": "float"})
            items = data.get("data")
            if not isinstance(items, list) or len(items) != len(batch):
                raise EmbeddingError(f"Embedding 响应条数异常：期望 {len(batch)}，实际 {len(items or [])}")
            # 按 index 还原顺序，防止服务端乱序返回导致向量与文本错配
            ordered = sorted(items, key=lambda item: int(item["index"]))
            vectors.extend([float(x) for x in item["embedding"]] for item in ordered)
            usage = data.get("usage") or {}
            total_tokens += int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
        return EmbeddingResult(vectors=vectors, embed_tokens=total_tokens)
