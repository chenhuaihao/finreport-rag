"""系统与可观测只读路由：/health、/api/documents、/api/traces。"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.core.config import ConfigMode
from app.observability.traces import get_daily_estimated_cost, list_traces, summarize_traces
from app.schemas.api import (
    DocumentItem,
    DocumentsResponse,
    HealthResponse,
    TraceItem,
    TracesResponse,
    TracesSummary,
)

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """返回索引就绪计数、默认策略与当前模型配置（绝不输出任何 API Key）。"""
    runtime = request.app.state.runtime
    s = runtime.settings
    sqlite_counts = runtime.db.get_index_counts()
    chroma_counts = {
        "fixed_chunks": runtime.vector_store.count("fixed"),
        "child_chunks": runtime.vector_store.count("parent_child"),
    }
    ready = (
        runtime.credentials_ready
        and sqlite_counts["parent_chunks"] > 0
        and sqlite_counts["child_chunks"] > 0
        and chroma_counts["child_chunks"] > 0
    )
    return HealthResponse(
        status="ok" if ready else "degraded",
        sqlite=sqlite_counts,
        chroma=chroma_counts,
        default_config_mode=s.default_config_mode,
        loaded_strategies=sorted(runtime.bm25_indexes.keys()),
        models={
            "llm_model": s.deepseek_model,
            "embedding_model": s.embedding_model,
            "rerank_model": s.rerank_model,
            "rerank_score_threshold": s.rerank_score_threshold,
            "max_context_chars": s.max_context_chars,
        },
        limits={
            "rate_limit_per_minute": s.rate_limit_per_minute,
            "api_read_rate_limit_per_minute": s.api_read_rate_limit_per_minute,
            "daily_qa_limit": s.daily_qa_limit,
            "daily_ip_qa_limit": s.daily_ip_qa_limit,
            "daily_budget_cny": s.daily_budget_cny,
            "trust_proxy_headers": s.trust_proxy_headers,
        },
        startup_ms=runtime.startup_ms,
    )


@router.get("/api/documents", response_model=DocumentsResponse)
def list_ingested_documents(request: Request) -> DocumentsResponse:
    """返回已入库公司、报告期与文档明细列表。"""
    request.app.state.guards.check_read(request)
    docs = request.app.state.runtime.db.list_documents()
    companies = sorted({d["company"] for d in docs})
    fiscal_years = sorted({int(d["fiscal_year"]) for d in docs}, reverse=True)
    return DocumentsResponse(
        companies=companies,
        fiscal_years=fiscal_years,
        documents=[DocumentItem(**d) for d in docs],
    )


@router.get("/api/traces", response_model=TracesResponse)
def get_query_traces(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    mode: ConfigMode | None = Query(default=None),
) -> TracesResponse:
    """分页返回近期 query_traces 摘要及 Avg/P95 延迟、降级次数与费用统计。"""
    request.app.state.guards.check_read(request)
    runtime = request.app.state.runtime
    raw_items, total = list_traces(runtime.db, limit=limit, offset=offset, config_mode=mode)
    summary_data = summarize_traces(runtime.db, config_mode=mode)
    today_cost, today_count = get_daily_estimated_cost(runtime.db)
    summary = TracesSummary(
        **summary_data,
        today_cost_cny=round(today_cost, 6),
        today_count=today_count,
        daily_budget_cny=runtime.settings.daily_budget_cny,
    )
    return TracesResponse(
        items=[TraceItem(**item) for item in raw_items],
        total=total,
        limit=limit,
        offset=offset,
        summary=summary,
    )
