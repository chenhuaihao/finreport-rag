"""真实适配器离线测试：用 httpx.MockTransport 截获请求，验证 usage 解析、分批、重试与超时行为。"""

from __future__ import annotations

import json
import socket

import httpx
import pytest

from app.llm.client import DeepSeekChatClient
from app.llm.embedding import EmbeddingError, SiliconFlowEmbeddingClient
from app.retrieval.reranker import RerankError, SiliconFlowReranker


def _chat_payload(with_usage: bool = True) -> dict:
    payload = {
        "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "deepseek-chat",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "答案 [比亚迪 P.11]"}, "finish_reason": "stop"}],
    }
    if with_usage:
        payload["usage"] = {"prompt_tokens": 321, "completion_tokens": 45, "total_tokens": 366}
    return payload


def test_deepseek_usage_parsing() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_payload(with_usage=seen.get("usage", True)))

    client = DeepSeekChatClient(api_key="sk-test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.chat([{"role": "user", "content": "营业收入？"}], max_tokens=600, temperature=0.1)
    assert seen["path"].endswith("/chat/completions")
    assert seen["body"]["max_tokens"] == 600 and seen["body"]["model"] == "deepseek-chat"
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("答案 [比亚迪 P.11]", 321, 45)

    seen["usage"] = False
    no_usage = client.chat([{"role": "user", "content": "q"}], max_tokens=10, temperature=0.0)
    assert (no_usage.prompt_tokens, no_usage.completion_tokens) == (0, 0)

    with pytest.raises(EnvironmentError):
        DeepSeekChatClient(api_key="")


def test_embedding_batching_retry_and_order() -> None:
    state = {"calls": 0, "sizes": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer sk-test"
        if state["calls"] == 1:
            return httpx.Response(503, json={"error": "busy"})
        body = json.loads(request.content)
        inputs = body["input"]
        state["sizes"].append(len(inputs))
        data = [{"object": "embedding", "index": i, "embedding": [float(len(t)), float(i)]} for i, t in enumerate(inputs)]
        data.reverse()  # 故意乱序，验证按 index 还原
        return httpx.Response(200, json={"data": data, "model": body["model"], "usage": {"prompt_tokens": 5 * len(inputs), "total_tokens": 5 * len(inputs)}})

    client = SiliconFlowEmbeddingClient(api_key="sk-test", batch_size=10, max_retries=2, backoff_sec=0.0, transport=httpx.MockTransport(handler))
    texts = [f"文本{i}" + "x" * i for i in range(23)]
    result = client.embed(texts)
    assert state["calls"] == 4 and state["sizes"] == [10, 10, 3], "首批 503 重试 1 次，之后按 10/10/3 分批"
    assert len(result.vectors) == 23 and result.embed_tokens == 115
    assert [v[0] for v in result.vectors] == [float(len(t)) for t in texts], "向量顺序必须与输入一致"


def test_embedding_no_retry_on_auth_error_and_exhaustion() -> None:
    calls = {"n": 0}

    def unauthorized(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": "invalid key"})

    client = SiliconFlowEmbeddingClient(api_key="sk-bad", backoff_sec=0.0, transport=httpx.MockTransport(unauthorized))
    with pytest.raises(httpx.HTTPStatusError):
        client.embed(["营业收入"])
    assert calls["n"] == 1, "401 属于不可恢复错误，不得重试"

    def always_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("模拟超时", request=request)

    flaky = SiliconFlowEmbeddingClient(api_key="sk-test", max_retries=2, backoff_sec=0.0, transport=httpx.MockTransport(always_timeout))
    with pytest.raises(EmbeddingError):
        flaky.embed(["营业收入"])


def test_reranker_parsing_and_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["top_n"] == 2 and body["model"] == "BAAI/bge-reranker-v2-m3"
        return httpx.Response(200, json={
            "results": [{"index": 0, "relevance_score": 0.3}, {"index": 2, "relevance_score": 0.9}],
            "meta": {"tokens": {"input_tokens": 50, "output_tokens": 0}},
        })

    reranker = SiliconFlowReranker(api_key="sk-test", transport=httpx.MockTransport(handler))
    result = reranker.rerank("营业收入", ["a", "b", "c"], top_n=2)
    assert result.ranked == [(2, 0.9), (0, 0.3)] and result.tokens == 50

    def bad_index(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 7, "relevance_score": 0.5}]})

    with pytest.raises(RerankError):
        SiliconFlowReranker(api_key="sk-test", transport=httpx.MockTransport(bad_index)).rerank("q", ["a"], top_n=1)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("模拟重排超时", request=request)

    with pytest.raises(httpx.TimeoutException):
        SiliconFlowReranker(api_key="sk-test", transport=httpx.MockTransport(timeout)).rerank("q", ["a"], top_n=1)


def test_network_guard_blocks_external_connections() -> None:
    with pytest.raises(RuntimeError, match="禁止外部网络"):
        socket.create_connection(("203.0.113.10", 443), timeout=1)
