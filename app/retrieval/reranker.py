"""二阶段在线重排：硅基流动 BAAI/bge-reranker-v2-m3（不重试，超时/异常交由管线降级回 RRF）。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx
from pydantic import BaseModel

from app.core.config import Settings


class RerankError(RuntimeError):
    """重排响应结构非法。"""


class RerankResult(BaseModel):
    """ranked 为 (原候选下标, 相关性分数)，按分数降序。"""

    ranked: list[tuple[int, float]]
    tokens: int = 0


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: list[str], top_n: int) -> RerankResult:
        raise NotImplementedError


class SiliconFlowReranker(BaseReranker):
    """同步 httpx 重排客户端。刻意不做重试：重排是锦上添花，超时直接降级比加倍延迟更划算。"""

    def __init__(
        self,
        api_key: str,
        url: str = "https://api.siliconflow.cn/v1/rerank",
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout_sec: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise EnvironmentError("缺少 RERANK_API_KEY / EMBEDDING_API_KEY，请在本地 .env 中配置")
        self.url = url
        self.model = model
        self._http = httpx.Client(
            timeout=timeout_sec,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> SiliconFlowReranker:
        return cls(
            api_key=settings.rerank_api_key,
            url=settings.rerank_base_url,
            model=settings.rerank_model,
            timeout_sec=settings.rerank_timeout_sec,
        )

    def rerank(self, query: str, documents: list[str], top_n: int) -> RerankResult:
        if not documents:
            return RerankResult(ranked=[])
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        resp = self._http.post(self.url, json=payload)  # httpx.TimeoutException 原样上抛
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results")
        if not isinstance(results, list):
            raise RerankError("重排响应缺少 results 列表")
        ranked: list[tuple[int, float]] = []
        for item in results:
            idx = int(item["index"])
            if not 0 <= idx < len(documents):
                raise RerankError(f"重排返回越界下标 {idx}（候选数 {len(documents)}）")
            ranked.append((idx, float(item["relevance_score"])))
        ranked.sort(key=lambda x: -x[1])
        # 兼容 meta.tokens 与顶层 tokens 两种计费字段
        tokens_info = (data.get("meta") or {}).get("tokens") or data.get("tokens") or {}
        tokens = int(tokens_info.get("input_tokens") or 0) + int(tokens_info.get("output_tokens") or 0)
        return RerankResult(ranked=ranked, tokens=tokens)
