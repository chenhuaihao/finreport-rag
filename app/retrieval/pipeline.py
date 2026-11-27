"""问答编排管线：元数据过滤 → BM25+向量 RRF → 在线重排/降级 → 父块回溯 → 围栏生成 → Trace 落盘。"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from app.core.config import MODE_SPECS, Settings
from app.db.database import Database
from app.llm.client import BaseChatClient
from app.llm.embedding import BaseEmbeddingClient
from app.observability.traces import TraceRecord, estimate_cost_cny, insert_trace
from app.retrieval.bm25_index import BM25Index
from app.retrieval.fusion import FusedCandidate, backtrack_parents, rrf_fuse
from app.retrieval.prompt_guard import REFUSAL_TEXT, build_messages, extract_citations, is_refusal
from app.retrieval.reranker import BaseReranker, RerankError
from app.retrieval.vector_store import ChromaVectorStore
from app.schemas.document import ChildChunk, ParentChunk
from app.schemas.qa import Citation, QARequest, QAResponse, RetrievedChunk, StageTimings, UsageStats

logger = logging.getLogger(__name__)

Selected = list[tuple[ParentChunk, list[FusedCandidate]]]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


class QAPipeline:
    """同步问答编排器；所有外部依赖通过构造函数注入，离线测试可整体替换为 Fake。"""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        bm25_indexes: dict[str, BM25Index],
        vector_store: ChromaVectorStore,
        embedder: BaseEmbeddingClient,
        llm: BaseChatClient,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.bm25_indexes = bm25_indexes
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm = llm
        self.reranker = reranker

    def answer(
        self,
        req: QARequest,
        *,
        generate: bool = True,
        persist_trace: bool = True,
    ) -> QAResponse:
        s = self.settings
        mode = req.config_mode or s.default_config_mode
        spec = MODE_SPECS[mode]
        filters = req.metadata_filters()
        trace_id = uuid.uuid4().hex
        timings, usage = StageTimings(), UsageStats()
        t_total = time.perf_counter()

        selected: Selected = []
        citations: list[Citation] = []
        answer, refused = "", False
        degraded, vector_degraded = False, False
        top1: float | None = None
        candidates_in = 0
        error_type: str | None = None
        try:
            index = self.bm25_indexes.get(spec.strategy)
            if index is None:
                raise KeyError(f"未加载切分策略 {spec.strategy} 的 BM25 索引")
            t = time.perf_counter()
            bm25_hits = [c for c, _ in index.search(req.query, s.bm25_top_k, filters)]
            timings.bm25_ms = _ms(t)
            vec_hits, vector_degraded = self._vector_search(spec.strategy, index, req.query, filters, timings, usage)

            is_pc = spec.strategy == "parent_child"
            # parent_child 先取 Top-20 候选子块池再按 parent_id 去重凑满 5 个父块，避免同父块多个子块挤占槽位
            pool = s.rrf_top_k if (spec.use_rerank or is_pc) else s.final_top_k
            fused = rrf_fuse(bm25_hits, vec_hits, k=s.rrf_k, top_n=pool)
            candidates_in = len(fused)

            gate_refuse = False
            if spec.use_rerank and fused:
                fused, degraded, top1, gate_refuse = self._rerank(req.query, fused, timings, usage, keep_all=is_pc)

            if fused and not gate_refuse:
                parents = self.db.get_parents([c.child.parent_id for c in fused])
                selected = backtrack_parents(fused, parents, s.max_context_chars, max_parents=s.final_top_k)

            if not selected:
                # 无候选 / 重排低于阈值：直接拒答，不调用 LLM，节省费用
                answer, refused = REFUSAL_TEXT, True
            elif not generate:
                # 仅检索模式（如消融实验省预算组）：跳过 LLM 生成，保持 0 生成费用
                answer, refused = "", False
            else:
                parent_list = [p for p, _ in selected]
                answer = self._generate(req.query, parent_list, timings, usage)
                refused = is_refusal(answer)
                citations = extract_citations(answer, parent_list)
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            timings.total_ms = _ms(t_total)
            usage.estimated_cost_cny = estimate_cost_cny(
                s, usage.prompt_tokens, usage.completion_tokens, usage.embed_tokens, usage.rerank_calls
            )
            if error_type is None and vector_degraded:
                error_type = "vector_degraded"
            if persist_trace:
                self._persist_trace(
                    trace_id, req, mode, filters, timings, usage, candidates_in,
                    len(selected), top1, degraded, refused, error_type,
                )

        return QAResponse(
            trace_id=trace_id,
            answer=answer,
            refused=refused,
            config_mode=mode,
            rerank_degraded=degraded,
            vector_degraded=vector_degraded,
            top1_rerank_score=top1,
            candidates_in=candidates_in,
            chunks=[self._to_retrieved(p, cands) for p, cands in selected],
            citations=citations,
            citation_missing=generate and (not refused) and not citations,
            timings=timings,
            usage=usage,
        )

    def _vector_search(
        self,
        strategy: str,
        index: BM25Index,
        query: str,
        filters: dict[str, Any],
        timings: StageTimings,
        usage: UsageStats,
    ) -> tuple[list[ChildChunk], bool]:
        """查询向量化 + Chroma 检索；故障时降级为纯 BM25（记录告警，不静默吞掉）。"""
        try:
            t = time.perf_counter()
            emb = self.embedder.embed([query])
            timings.embed_ms = _ms(t)
            usage.embed_tokens += emb.embed_tokens
            t = time.perf_counter()
            hits = self.vector_store.search(strategy, emb.vectors[0], self.settings.vector_top_k, filters)
            timings.vector_ms = _ms(t)
        except Exception as exc:
            logger.warning("向量检索失败，降级为纯 BM25：%s: %s", type(exc).__name__, exc)
            return [], True
        children: list[ChildChunk] = []
        for chunk_id, _dist in hits:
            child = index.get(chunk_id)
            if child is None:
                logger.warning("向量命中 %s 不在 SQLite 子块表中，Chroma 与 SQLite 可能不同步", chunk_id)
                continue
            children.append(child)
        return children, False

    def _rerank(
        self,
        query: str,
        fused: list[FusedCandidate],
        timings: StageTimings,
        usage: UsageStats,
        *,
        keep_all: bool = False,
    ) -> tuple[list[FusedCandidate], bool, float | None, bool]:
        """返回 (精排后候选, 是否降级, top1 分数, 是否触发阈值拒答)。"""
        if not fused:
            return [], False, None, False
        s = self.settings
        top_n = len(fused) if keep_all else min(s.final_top_k, len(fused))
        t = time.perf_counter()
        try:
            if self.reranker is None:
                raise RerankError("未配置重排器")
            usage.rerank_calls += 1  # 超时的请求也可能已计费，按发起次数计
            result = self.reranker.rerank(query, [c.child.content for c in fused], top_n=top_n)
            usage.rerank_tokens += result.tokens
            if not result.ranked:
                raise RerankError("重排返回空结果")
            reranked: list[FusedCandidate] = []
            for idx, score in result.ranked[:top_n]:
                fused[idx].rerank_score = score
                reranked.append(fused[idx])
            top1 = reranked[0].rerank_score
            gate = top1 is not None and top1 < s.rerank_score_threshold
            return reranked, False, top1, gate
        except Exception as exc:
            # 超时 / HTTP 错误 / 响应非法一律降级回 RRF 排序；降级时 RRF 分不可比，不做阈值门控
            logger.warning("重排失败，降级为 RRF 排序：%s: %s", type(exc).__name__, exc)
            fallback = fused if keep_all else fused[: s.final_top_k]
            return fallback, True, None, False
        finally:
            timings.rerank_ms = _ms(t)

    def _generate(self, query: str, parents: list[ParentChunk], timings: StageTimings, usage: UsageStats) -> str:
        messages = build_messages(query, parents)
        t = time.perf_counter()
        try:
            result = self.llm.chat(messages, max_tokens=self.settings.llm_max_tokens, temperature=self.settings.llm_temperature)
        finally:
            timings.llm_ms = _ms(t)
        usage.prompt_tokens += result.prompt_tokens
        usage.completion_tokens += result.completion_tokens
        return result.text.strip() or REFUSAL_TEXT

    @staticmethod
    def _to_retrieved(parent: ParentChunk, cands: list[FusedCandidate]) -> RetrievedChunk:
        rerank_scores = [c.rerank_score for c in cands if c.rerank_score is not None]
        return RetrievedChunk(
            parent_id=parent.parent_id, doc_id=parent.doc_id, company=parent.company,
            fiscal_year=parent.fiscal_year, page_no=parent.page_no, page_end=parent.page_end,
            section=parent.section, content_type=parent.content_type, content=parent.content,
            rrf_score=round(max(c.rrf_score for c in cands), 6),
            rerank_score=max(rerank_scores) if rerank_scores else None,
            child_ids=[c.child.chunk_id for c in cands],
            metadata=dict(parent.metadata),
        )

    def _persist_trace(
        self,
        trace_id: str,
        req: QARequest,
        mode: str,
        filters: dict[str, Any],
        timings: StageTimings,
        usage: UsageStats,
        candidates_in: int,
        chunks_used: int,
        top1: float | None,
        degraded: bool,
        refused: bool,
        error_type: str | None,
    ) -> None:
        """写 trace 失败只记录异常日志，绝不掩盖主流程结果或原始异常。"""
        try:
            insert_trace(
                self.db,
                TraceRecord(
                    trace_id=trace_id, query=req.query,
                    company_filter=json.dumps(filters, ensure_ascii=False) if filters else None,
                    config_mode=mode, **timings.model_dump(),
                    candidates_in=candidates_in, chunks_used=chunks_used, top1_rerank_score=top1,
                    rerank_degraded=degraded, refused=refused,
                    embed_tokens=usage.embed_tokens, prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens, rerank_tokens=usage.rerank_tokens,
                    estimated_cost_cny=usage.estimated_cost_cny, error_type=error_type,
                ),
            )
        except Exception:
            logger.exception("query_traces 写入失败（trace_id=%s）", trace_id)
