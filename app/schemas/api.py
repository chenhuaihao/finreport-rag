"""Web 服务层 Pydantic v2 请求与响应模型（与内部管线解耦，避免破坏原有签名）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from app.core.config import ConfigMode
from app.schemas.qa import Citation, StageTimings, UsageStats


def _empty_to_none(val: Any) -> Any:
    if isinstance(val, str) and val.strip() == "":
        return None
    return val


class QAApiRequest(BaseModel):
    """POST /api/qa 请求体；mode 同时兼容 config_mode 别名。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=500)
    company: str | None = Field(default=None, max_length=30)
    fiscal_year: int | None = Field(default=None, ge=2000, le=2100)
    doc_type: Literal["annual_report", "financial_csv"] | None = None
    mode: ConfigMode | None = Field(default=None, validation_alias=AliasChoices("mode", "config_mode"))

    @field_validator("company", "fiscal_year", "doc_type", "mode", mode="before")
    @classmethod
    def _normalize_empty(cls, value: Any) -> Any:
        return _empty_to_none(value)


class EvidenceItem(BaseModel):
    """面向前端审阅台的精简溯源证据卡片。"""

    parent_id: str
    doc_id: str
    company: str
    fiscal_year: int
    page_no: int
    page_end: int
    section: str = ""
    content_type: str
    snippet: str
    score: float
    score_type: Literal["rerank", "rrf"]
    rrf_score: float
    rerank_score: float | None = None


class QAApiResponse(BaseModel):
    """POST /api/qa 响应体：答案、拒答标志、引用校验、证据卡片、耗时与估算成本。"""

    trace_id: str
    answer: str
    refused: bool
    mode: str
    rerank_degraded: bool = False
    vector_degraded: bool = False
    citation_missing: bool = False
    top1_rerank_score: float | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidences: list[EvidenceItem] = Field(default_factory=list)
    timings: StageTimings = Field(default_factory=StageTimings)
    usage: UsageStats = Field(default_factory=UsageStats)


class DocumentItem(BaseModel):
    doc_id: str
    company: str
    fiscal_year: int
    doc_type: str
    page_count: int
    chunk_count: int


class DocumentsResponse(BaseModel):
    companies: list[str]
    fiscal_years: list[int]
    documents: list[DocumentItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    sqlite: dict[str, Any]
    chroma: dict[str, int]
    default_config_mode: ConfigMode
    loaded_strategies: list[str]
    models: dict[str, Any]
    limits: dict[str, Any]
    startup_ms: float


class TraceItem(BaseModel):
    trace_id: str
    created_at: str
    query: str
    company_filter: str | None = None
    config_mode: str
    bm25_ms: float
    embed_ms: float
    vector_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    candidates_in: int
    chunks_used: int
    top1_rerank_score: float | None = None
    rerank_degraded: bool
    refused: bool
    embed_tokens: int
    prompt_tokens: int
    completion_tokens: int
    rerank_tokens: int
    estimated_cost_cny: float
    error_type: str | None = None


class TracesSummary(BaseModel):
    count: int
    config_mode: str | None = None
    stages: dict[str, dict[str, float]]
    tokens: dict[str, int]
    total_cost_cny: float
    avg_cost_cny: float
    refusal_count: int
    refusal_rate: float
    degraded_count: int
    degraded_rate: float
    error_count: int
    today_cost_cny: float
    today_count: int
    daily_budget_cny: float


class TracesResponse(BaseModel):
    items: list[TraceItem]
    total: int
    limit: int
    offset: int
    summary: TracesSummary
