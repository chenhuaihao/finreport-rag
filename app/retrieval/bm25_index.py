"""jieba + rank-bm25 本地稀疏检索（每种切分策略一个内存索引，支持元数据等值过滤）。"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from app.schemas.document import ChildChunk

# 补充高频财报术语，避免被 jieba 切碎影响召回
_FIN_TERMS = (
    "营业收入", "营业成本", "归属于上市公司股东的净利润", "扣除非经常性损益", "非经常性损益",
    "经营活动产生的现金流量净额", "研发投入", "研发费用", "毛利率", "净资产收益率", "每股收益",
    "资产负债表", "利润表", "现金流量表", "比亚迪", "迈瑞医疗", "汇川技术",
)
_STOPWORDS = frozenset({"的", "了", "和", "与", "及", "或", "是", "在", "为", "对", "其", "等", "之", "以", "并", "将", "被", "也", "该", "吗", "呢", "多少", "什么", "如何"})
_HAS_WORD_CHAR = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

_jieba_lock = threading.Lock()
_jieba_ready = False


def _ensure_jieba() -> None:
    global _jieba_ready
    with _jieba_lock:
        if _jieba_ready:
            return
        jieba.setLogLevel(logging.WARNING)
        for term in _FIN_TERMS:
            jieba.add_word(term)
        _jieba_ready = True


def tokenize(text: str) -> list[str]:
    """搜索引擎模式分词，去掉纯标点与停用词。"""
    _ensure_jieba()
    tokens: list[str] = []
    for tok in jieba.lcut_for_search(text.lower()):
        tok = tok.strip()
        if tok and tok not in _STOPWORDS and _HAS_WORD_CHAR.search(tok):
            tokens.append(tok)
    return tokens


def matches_filter(child: ChildChunk, filters: dict[str, Any] | None) -> bool:
    """与 Chroma where 语义一致的扁平等值过滤。"""
    if not filters:
        return True
    return all(getattr(child, key, None) == value for key, value in filters.items())


class BM25Index:
    """单策略 BM25 内存索引；构建后只读，可被多线程并发查询。"""

    def __init__(self, children: list[ChildChunk]) -> None:
        self._children = list(children)
        self._by_id = {c.chunk_id: c for c in self._children}
        self._token_sets: list[frozenset[str]] = []
        corpus: list[list[str]] = []
        for c in self._children:
            toks = tokenize(f"{c.section}\n{c.content}")
            corpus.append(toks)
            self._token_sets.append(frozenset(toks))
        # 全部文档为空时 BM25Okapi 会除零，此时视为空索引
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    def __len__(self) -> int:
        return len(self._children)

    def get(self, chunk_id: str) -> ChildChunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[tuple[ChildChunk, float]]:
        """先按元数据过滤，再按 BM25 分数降序返回至少有 1 个词项重合的子块。"""
        if self._bm25 is None or top_k <= 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scores = self._bm25.get_scores(q_tokens)
        # 用词项重合而非 score>0 判定命中：小语料下 Okapi IDF 可能为负，会误杀真实命中
        hits = [
            (i, float(scores[i]))
            for i, child in enumerate(self._children)
            if q_set & self._token_sets[i] and matches_filter(child, filters)
        ]
        hits.sort(key=lambda x: (-x[1], self._children[x[0]].chunk_id))
        return [(self._children[i], s) for i, s in hits[:top_k]]
