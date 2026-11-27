"""query_traces 落盘、单次请求成本估算与分段耗时 Avg/P95 汇总。"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.db.database import Database

BEIJING_TZ = timezone(timedelta(hours=8))
STAGE_COLUMNS = ("bm25_ms", "embed_ms", "vector_ms", "rerank_ms", "llm_ms", "total_ms")
TOKEN_COLUMNS = ("embed_tokens", "prompt_tokens", "completion_tokens", "rerank_tokens")
TRACE_COLUMNS = (
    "trace_id", "created_at", "query", "company_filter", "config_mode", *STAGE_COLUMNS,
    "candidates_in", "chunks_used", "top1_rerank_score", "rerank_degraded", "refused",
    *TOKEN_COLUMNS, "estimated_cost_cny", "error_type",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def beijing_day_start_utc_iso(now: datetime | None = None) -> str:
    """计算北京时间当日 00:00:00+08:00 对应的 UTC ISO 字符串，与 created_at 口径一致。"""
    current = (now.astimezone(BEIJING_TZ) if now else datetime.now(BEIJING_TZ))
    day_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    return day_start.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class TraceRecord(BaseModel):
    """query_traces 单行记录。"""

    trace_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    query: str
    company_filter: str | None = None
    config_mode: str
    bm25_ms: float = 0.0
    embed_ms: float = 0.0
    vector_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    candidates_in: int = 0
    chunks_used: int = 0
    top1_rerank_score: float | None = None
    rerank_degraded: bool = False
    refused: bool = False
    embed_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rerank_tokens: int = 0
    estimated_cost_cny: float = 0.0
    error_type: str | None = None


def estimate_cost_cny(
    settings: Settings,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    embed_tokens: int = 0,
    rerank_calls: int = 0,
) -> float:
    """按 .env 单价估算单次请求费用（人民币，保留 8 位小数）。"""
    token_cost = (
        settings.deepseek_input_price_per_1m_cny * prompt_tokens
        + settings.deepseek_output_price_per_1m_cny * completion_tokens
        + settings.embedding_price_per_1m_cny * embed_tokens
    ) / 1_000_000
    rerank_cost = settings.rerank_price_per_1k_req_cny * rerank_calls / 1000
    return round(token_cost + rerank_cost, 8)


def insert_trace(db: Database, record: TraceRecord) -> None:
    """写入一行 trace（布尔值落为 0/1）。"""
    data = record.model_dump()
    values = [int(data[c]) if isinstance(data[c], bool) else data[c] for c in TRACE_COLUMNS]
    marks = ", ".join("?" for _ in TRACE_COLUMNS)
    db.execute(f"INSERT INTO query_traces ({', '.join(TRACE_COLUMNS)}) VALUES ({marks})", values)


def percentile_nearest_rank(values: list[float], pct: float) -> float:
    """最近秩法分位数（SQLite 无内置分位函数，在 Python 侧计算）；空列表返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def summarize_traces(
    db: Database,
    config_mode: str | None = None,
    since_iso: str | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """汇总最近 limit 条 trace：各阶段 Avg/P95 耗时、Token 总量、费用、拒答/降级/错误率。"""
    clauses: list[str] = []
    params: list[Any] = []
    if config_mode:
        clauses.append("config_mode = ?")
        params.append(config_mode)
    if since_iso:
        clauses.append("created_at >= ?")
        params.append(since_iso)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    cols = ", ".join((*STAGE_COLUMNS, *TOKEN_COLUMNS, "estimated_cost_cny", "refused", "rerank_degraded", "error_type"))
    rows = db.fetchall(f"SELECT {cols} FROM query_traces {where} ORDER BY created_at DESC LIMIT ?", [*params, limit])

    count = len(rows)
    stages = {
        s: {
            "avg_ms": round(sum(r[s] for r in rows) / count, 2) if count else 0.0,
            "p95_ms": round(percentile_nearest_rank([r[s] for r in rows], 95), 2),
        }
        for s in STAGE_COLUMNS
    }
    total_cost = sum(r["estimated_cost_cny"] for r in rows)
    degraded_count = sum(1 for r in rows if r["rerank_degraded"])
    refusal_count = sum(1 for r in rows if r["refused"])
    return {
        "count": count,
        "config_mode": config_mode,
        "stages": stages,
        "tokens": {t: int(sum(r[t] for r in rows)) for t in TOKEN_COLUMNS},
        "total_cost_cny": round(total_cost, 6),
        "avg_cost_cny": round(total_cost / count, 8) if count else 0.0,
        "refusal_count": refusal_count,
        "refusal_rate": round(refusal_count / count, 4) if count else 0.0,
        "degraded_count": degraded_count,
        "degraded_rate": round(degraded_count / count, 4) if count else 0.0,
        "error_count": sum(1 for r in rows if r["error_type"]),
    }


def get_daily_estimated_cost(db: Database, since_iso: str | None = None) -> tuple[float, int]:
    """统计指定起始 UTC 时间戳（默认北京时间今日 00:00）以来的累计估算费用与请求数。"""
    start_iso = since_iso or beijing_day_start_utc_iso()
    rows = db.fetchall(
        "SELECT COALESCE(SUM(estimated_cost_cny), 0.0) AS cost_sum, COUNT(*) AS cnt "
        "FROM query_traces WHERE created_at >= ?",
        (start_iso,),
    )
    row = rows[0]
    return float(row["cost_sum"] or 0.0), int(row["cnt"] or 0)


def list_traces(
    db: Database,
    limit: int = 20,
    offset: int = 0,
    config_mode: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """分页查询近期 query_traces 摘要与总记录数。"""
    clauses: list[str] = []
    params: list[Any] = []
    if config_mode:
        clauses.append("config_mode = ?")
        params.append(config_mode)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    total = int(db.fetchall(f"SELECT COUNT(*) AS cnt FROM query_traces {where}", params)[0]["cnt"])
    cols = ", ".join(TRACE_COLUMNS)
    rows = db.fetchall(
        f"SELECT {cols} FROM query_traces {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["rerank_degraded"] = bool(item["rerank_degraded"])
        item["refused"] = bool(item["refused"])
        items.append(item)
    return items, total
