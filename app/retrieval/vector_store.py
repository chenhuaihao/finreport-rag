"""Chroma 本地持久化向量库：禁用默认 ONNX 模型、fixed/child 双集合隔离、where 元数据过滤。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.schemas.document import ChildChunk

logger = logging.getLogger(__name__)

COLLECTION_BY_STRATEGY = {"fixed": "fixed_chunks", "parent_child": "child_chunks"}
_UPSERT_BATCH = 1000


class _DisabledDefaultEmbeddingFunction:
    """占位 EmbeddingFunction（兼容 Chroma 1.x 协议，沿用项目 1 方案）。

    阻止 Chroma 隐式加载或下载默认 ONNX 模型；本模块所有写入与查询都显式传入向量，
    正常路径永远不会触发 __call__。
    """

    def __init__(self) -> None:
        pass

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        raise RuntimeError("禁止触发 Chroma 默认 ONNX 模型，请通过在线 Embedding 客户端显式传入向量")

    def embed_query(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "manual_external_embedding"

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> _DisabledDefaultEmbeddingFunction:
        return _DisabledDefaultEmbeddingFunction()

    def validate_config_update(self, old_config: dict[str, Any], new_config: dict[str, Any]) -> None:
        return

    @staticmethod
    def validate_config(config: dict[str, Any]) -> None:
        return

    def is_legacy(self) -> bool:
        return False


def to_chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """扁平等值过滤转 Chroma where；多条件时 Chroma 要求显式 $and 包裹。"""
    clean = {k: v for k, v in (filters or {}).items() if v is not None}
    if not clean:
        return None
    conds = [{k: {"$eq": v}} for k, v in clean.items()]
    return conds[0] if len(conds) == 1 else {"$and": conds}


def child_metadata(child: ChildChunk) -> dict[str, Any]:
    """Chroma 元数据仅支持 str/int/float/bool，不能写入 None。"""
    return {
        "parent_id": child.parent_id,
        "strategy": child.strategy,
        "doc_id": child.doc_id,
        "company": child.company,
        "fiscal_year": int(child.fiscal_year),
        "doc_type": child.doc_type,
        "page_no": int(child.page_no),
        "page_end": int(child.page_end),
        "section": child.section or "",
        "content_type": child.content_type,
    }


class ChromaVectorStore:
    """按切分策略隔离的 Chroma 持久化集合（懒加载，关闭匿名遥测）。"""

    def __init__(self, persist_dir: str | Path) -> None:
        self._persist_dir = Path(persist_dir)
        self._client: Any = None
        self._collections: dict[str, Any] = {}

    def _get_client(self) -> Any:
        if self._client is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self._persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
            )
        return self._client

    def _collection(self, strategy: str) -> Any:
        if strategy not in COLLECTION_BY_STRATEGY:
            raise ValueError(f"未知切分策略：{strategy}")
        if strategy not in self._collections:
            self._collections[strategy] = self._get_client().get_or_create_collection(
                name=COLLECTION_BY_STRATEGY[strategy],
                embedding_function=_DisabledDefaultEmbeddingFunction(),
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[strategy]

    def count(self, strategy: str) -> int:
        return int(self._collection(strategy).count())

    def count_by_doc(self, strategy: str, doc_id: str) -> int:
        """统计指定策略集合中某文档的向量条数（用于增量指纹一致性校验）。"""
        coll = self._collection(strategy)
        if int(coll.count()) == 0:
            return 0
        res = coll.get(where={"doc_id": {"$eq": doc_id}}, include=[])
        return len(res.get("ids") or [])

    def delete_document(self, strategy: str, doc_id: str) -> None:
        """按 (doc_id, strategy) 粒度删除单文档向量，不影响其他文档或另一套策略集合。"""
        coll = self._collection(strategy)
        if int(coll.count()) == 0:
            return
        coll.delete(where={"doc_id": {"$eq": doc_id}})

    def upsert(self, strategy: str, children: list[ChildChunk], embeddings: list[list[float]]) -> None:
        """按 chunk_id 幂等写入子块向量。"""
        if len(children) != len(embeddings):
            raise ValueError(f"子块数 {len(children)} 与向量数 {len(embeddings)} 不一致")
        coll = self._collection(strategy)
        for start in range(0, len(children), _UPSERT_BATCH):
            batch = children[start : start + _UPSERT_BATCH]
            coll.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings[start : start + _UPSERT_BATCH],
                documents=[c.content for c in batch],
                metadatas=[child_metadata(c) for c in batch],
            )

    def search(
        self,
        strategy: str,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        """返回 [(chunk_id, 余弦距离)]，距离越小越相似。"""
        coll = self._collection(strategy)
        total = int(coll.count())
        if total == 0 or top_k <= 0:
            return []
        res = coll.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            where=to_chroma_where(filters),
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [(cid, float(d)) for cid, d in zip(ids, dists)]

    def reset(self, strategy: str) -> None:
        """删除整个集合（切换 Embedding 模型或维度变化时全量重建用）。"""
        name = COLLECTION_BY_STRATEGY[strategy]
        client = self._get_client()
        if name in {c if isinstance(c, str) else c.name for c in client.list_collections()}:
            client.delete_collection(name=name)
        self._collections.pop(strategy, None)
