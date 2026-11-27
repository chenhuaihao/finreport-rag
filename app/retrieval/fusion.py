"""RRF 融合与子块→父块回溯去重（含上下文字数预算控制）。"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass

from app.schemas.document import ChildChunk, ParentChunk

logger = logging.getLogger(__name__)


@dataclass
class FusedCandidate:
    """一个子块候选在两路检索中的排名、RRF 分与（可选）重排分。"""

    child: ChildChunk
    rrf_score: float = 0.0
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None

    @property
    def best_rank(self) -> int:
        ranks = [r for r in (self.bm25_rank, self.vector_rank) if r is not None]
        return min(ranks) if ranks else 10**9


def rrf_fuse(
    bm25_hits: list[ChildChunk],
    vector_hits: list[ChildChunk],
    k: int = 60,
    top_n: int = 20,
) -> list[FusedCandidate]:
    """Reciprocal Rank Fusion：score = Σ 1/(k + rank)，同一路内重复命中只计一次。"""
    if k <= 0:
        raise ValueError("RRF 常数 k 必须为正数")
    pool: dict[str, FusedCandidate] = {}
    for rank, child in enumerate(bm25_hits, start=1):
        cand = pool.setdefault(child.chunk_id, FusedCandidate(child=child))
        if cand.bm25_rank is None:
            cand.bm25_rank = rank
            cand.rrf_score += 1.0 / (k + rank)
    for rank, child in enumerate(vector_hits, start=1):
        cand = pool.setdefault(child.chunk_id, FusedCandidate(child=child))
        if cand.vector_rank is None:
            cand.vector_rank = rank
            cand.rrf_score += 1.0 / (k + rank)
    # 同分时按最好单路排名、再按 chunk_id 排序，保证结果确定可复现
    ordered = sorted(pool.values(), key=lambda c: (-c.rrf_score, c.best_rank, c.child.chunk_id))
    return ordered[: max(top_n, 0)]


def backtrack_parents(
    candidates: list[FusedCandidate],
    parents: dict[str, ParentChunk],
    max_chars: int,
    max_parents: int | None = None,
) -> list[tuple[ParentChunk, list[FusedCandidate]]]:
    """按候选顺序对 parent_id 保序去重，凑满 max_parents 个不同父块（并受 max_chars 预算控制，首个必留）。"""
    grouped: OrderedDict[str, list[FusedCandidate]] = OrderedDict()
    for cand in candidates:
        pid = cand.child.parent_id
        if pid not in parents:
            logger.warning("子块 %s 的父块 %s 不在 SQLite 中，索引可能不同步，已跳过", cand.child.chunk_id, pid)
            continue
        grouped.setdefault(pid, []).append(cand)

    selected: list[tuple[ParentChunk, list[FusedCandidate]]] = []
    used = 0
    for pid, cands in grouped.items():
        if max_parents is not None and len(selected) >= max_parents:
            break
        parent = parents[pid]
        if selected and used + parent.char_count > max_chars:
            continue
        selected.append((parent, cands))
        used += parent.char_count
    return selected
