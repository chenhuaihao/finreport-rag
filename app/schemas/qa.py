"""问答请求 / 响应 Pydantic v2 模型（管线与第 3 周 FastAPI 路由共用）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import ConfigMode


class QARequest(BaseModel):
    """单次问答请求；元数据过滤字段留空表示不过滤。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=500)
    company: str | None = Field(default=None, max_length=30)
    fiscal_year: int | None = Field(default=None, ge=2000, le=2100)
    doc_type: Literal["annual_report", "financial_csv"] | None = None
    config_mode: ConfigMode | None = None

    def metadata_filters(self) -> dict[str, Any]:
        """转换为 BM25 / Chroma 共用的扁平等值过滤条件。"""
        raw = {"company": self.company, "fiscal_year": self.fiscal_year, "doc_type": self.doc_type}
        return {k: v for k, v in raw.items() if v not in (None, "")}


class RetrievedChunk(BaseModel):
    """送入 LLM 的父块证据（含命中它的子块列表，便于前端高亮与评测归因）。"""

    parent_id: str
    doc_id: str
    company: str
    fiscal_year: int
    page_no: int
    page_end: int
    section: str = ""
    content_type: str
    content: str
    rrf_score: float
    rerank_score: float | None = None
    child_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """回答中出现的 [公司名 P.页码] 引用及其是否落在本次上下文内。"""

    company: str
    page_no: int
    valid: bool


class StageTimings(BaseModel):
    """分段耗时（毫秒）。"""

    bm25_ms: float = 0.0
    embed_ms: float = 0.0
    vector_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class UsageStats(BaseModel):
    """单次请求的真实 Token 用量与估算费用。"""

    embed_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rerank_tokens: int = 0
    rerank_calls: int = 0
    estimated_cost_cny: float = 0.0


class QAResponse(BaseModel):
    """问答结果：回答 + 证据 + 溯源校验 + 降级标记 + 耗时成本。"""

    trace_id: str
    answer: str
    refused: bool
    config_mode: str
    rerank_degraded: bool = False
    vector_degraded: bool = False
    top1_rerank_score: float | None = None
    candidates_in: int = 0
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    citation_missing: bool = False
    timings: StageTimings = Field(default_factory=StageTimings)
    usage: UsageStats = Field(default_factory=UsageStats)
