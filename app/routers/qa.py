"""问答路由：限流/预算熔断校验 + 线程池卸载同步 RAG 管线。"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from app.schemas.api import EvidenceItem, QAApiRequest, QAApiResponse
from app.schemas.qa import QARequest, RetrievedChunk

router = APIRouter(prefix="/api", tags=["qa"])


def _to_evidence(chunk: RetrievedChunk) -> EvidenceItem:
    has_rerank = chunk.rerank_score is not None
    return EvidenceItem(
        parent_id=chunk.parent_id,
        doc_id=chunk.doc_id,
        company=chunk.company,
        fiscal_year=chunk.fiscal_year,
        page_no=chunk.page_no,
        page_end=chunk.page_end,
        section=chunk.section,
        content_type=chunk.content_type,
        snippet=chunk.content,
        score=round(chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score, 6),
        score_type="rerank" if has_rerank else "rrf",
        rrf_score=chunk.rrf_score,
        rerank_score=chunk.rerank_score,
    )


@router.post("/qa", response_model=QAApiResponse)
async def answer_question(request: Request, payload: QAApiRequest) -> QAApiResponse:
    """执行公网限流与预算门禁后，在线程池运行 QAPipeline 避免阻塞事件循环。"""
    guards = request.app.state.guards
    runtime = request.app.state.runtime
    guards.check_qa(request)

    qa_req = QARequest(
        query=payload.query,
        company=payload.company,
        fiscal_year=payload.fiscal_year,
        doc_type=payload.doc_type,
        config_mode=payload.mode or runtime.settings.default_config_mode,
    )
    resp = await run_in_threadpool(runtime.pipeline.answer, qa_req, generate=True, persist_trace=True)
    return QAApiResponse(
        trace_id=resp.trace_id,
        answer=resp.answer,
        refused=resp.refused,
        mode=resp.config_mode,
        rerank_degraded=resp.rerank_degraded,
        vector_degraded=resp.vector_degraded,
        citation_missing=resp.citation_missing,
        top1_rerank_score=resp.top1_rerank_score,
        citations=resp.citations,
        evidences=[_to_evidence(chunk) for chunk in resp.chunks],
        timings=resp.timings,
        usage=resp.usage,
    )
