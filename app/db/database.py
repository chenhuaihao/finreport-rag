"""SQLite（WAL）连接管理、建表与父/子块批量读写；全部使用原生参数化 SQL，不引入 ORM。"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from app.schemas.document import ChildChunk, ParentChunk

# IN 查询分批大小：低于 SQLite 默认 999 个绑定变量上限
_SQLITE_MAX_PARAMS = 900

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id     TEXT PRIMARY KEY,
    strategy      TEXT NOT NULL CHECK (strategy IN ('fixed', 'parent_child')),
    doc_id        TEXT NOT NULL,
    company       TEXT NOT NULL,
    fiscal_year   INTEGER NOT NULL,
    doc_type      TEXT NOT NULL,
    page_no       INTEGER NOT NULL,
    page_end      INTEGER NOT NULL,
    section       TEXT NOT NULL DEFAULT '',
    content_type  TEXT NOT NULL,
    table_title   TEXT NOT NULL DEFAULT '',
    content       TEXT NOT NULL,
    char_count    INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id, strategy);

CREATE TABLE IF NOT EXISTS child_chunks (
    chunk_id     TEXT PRIMARY KEY,
    parent_id    TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    strategy     TEXT NOT NULL CHECK (strategy IN ('fixed', 'parent_child')),
    doc_id       TEXT NOT NULL,
    company      TEXT NOT NULL,
    fiscal_year  INTEGER NOT NULL,
    doc_type     TEXT NOT NULL,
    page_no      INTEGER NOT NULL,
    page_end     INTEGER NOT NULL,
    section      TEXT NOT NULL DEFAULT '',
    content_type TEXT NOT NULL,
    content      TEXT NOT NULL,
    char_count   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_child_strategy ON child_chunks(strategy, doc_id);
CREATE INDEX IF NOT EXISTS idx_child_parent ON child_chunks(parent_id);

CREATE TABLE IF NOT EXISTS query_traces (
    trace_id           TEXT PRIMARY KEY,
    created_at         TEXT NOT NULL,
    query              TEXT NOT NULL,
    company_filter     TEXT,
    config_mode        TEXT NOT NULL,
    bm25_ms            REAL NOT NULL DEFAULT 0,
    embed_ms           REAL NOT NULL DEFAULT 0,
    vector_ms          REAL NOT NULL DEFAULT 0,
    rerank_ms          REAL NOT NULL DEFAULT 0,
    llm_ms             REAL NOT NULL DEFAULT 0,
    total_ms           REAL NOT NULL DEFAULT 0,
    candidates_in      INTEGER NOT NULL DEFAULT 0,
    chunks_used        INTEGER NOT NULL DEFAULT 0,
    top1_rerank_score  REAL,
    rerank_degraded    INTEGER NOT NULL DEFAULT 0,
    refused            INTEGER NOT NULL DEFAULT 0,
    embed_tokens       INTEGER NOT NULL DEFAULT 0,
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    rerank_tokens      INTEGER NOT NULL DEFAULT 0,
    estimated_cost_cny REAL NOT NULL DEFAULT 0,
    error_type         TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_mode_time ON query_traces(config_mode, created_at);
"""

_PARENT_COLS = (
    "parent_id", "strategy", "doc_id", "company", "fiscal_year", "doc_type", "page_no",
    "page_end", "section", "content_type", "table_title", "content", "char_count", "metadata_json",
)
_CHILD_COLS = (
    "chunk_id", "parent_id", "strategy", "doc_id", "company", "fiscal_year", "doc_type",
    "page_no", "page_end", "section", "content_type", "content", "char_count",
)


def _upsert_sql(table: str, cols: tuple[str, ...], pk: str) -> str:
    """生成 UPSERT 语句。

    刻意不用 INSERT OR REPLACE：它会先 DELETE 旧父块行，触发外键 ON DELETE CASCADE
    把已写入的子块全部误删；ON CONFLICT DO UPDATE 只原地更新，不会级联。
    """
    placeholders = ", ".join("?" for _ in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != pk)
    return (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT({pk}) DO UPDATE SET {updates}"
    )


_PARENT_UPSERT = _upsert_sql("parent_chunks", _PARENT_COLS, "parent_id")
_CHILD_UPSERT = _upsert_sql("child_chunks", _CHILD_COLS, "chunk_id")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """打开 SQLite 连接并开启 WAL、外键约束与忙等待。"""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False：FastAPI 同步路由运行在线程池，由 Database 内部锁串行化访问
    conn = sqlite3.connect(path_str, check_same_thread=False, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _row_to_parent(row: sqlite3.Row) -> ParentChunk:
    return ParentChunk(
        parent_id=row["parent_id"], doc_id=row["doc_id"], company=row["company"],
        fiscal_year=row["fiscal_year"], doc_type=row["doc_type"], page_no=row["page_no"],
        page_end=row["page_end"], section=row["section"], content_type=row["content_type"],
        table_title=row["table_title"], content=row["content"], char_count=row["char_count"],
        metadata=json.loads(row["metadata_json"] or "{}"),
    )


def _row_to_child(row: sqlite3.Row) -> ChildChunk:
    return ChildChunk(**{col: row[col] for col in _CHILD_COLS})


class Database:
    """线程安全的 SQLite 访问封装（单连接 + 可重入锁）。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = connect(self.db_path)

    def init_schema(self) -> None:
        """幂等建表。"""
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._lock:
            self._conn.execute(sql, tuple(params))
            self._conn.commit()

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def upsert_parents(self, parents: Sequence[ParentChunk], strategy: str) -> None:
        """批量写入父块（同一事务）；strategy 由调用方显式指定。"""
        rows = [
            (
                p.parent_id, strategy, p.doc_id, p.company, p.fiscal_year, p.doc_type, p.page_no,
                p.page_end, p.section, p.content_type, p.table_title, p.content, p.char_count,
                json.dumps(p.metadata, ensure_ascii=False),
            )
            for p in parents
        ]
        self.executemany(_PARENT_UPSERT, rows)

    def upsert_children(self, children: Sequence[ChildChunk]) -> None:
        """批量写入子块；父块必须已存在（外键约束会拒绝孤儿子块）。"""
        rows = [tuple(getattr(c, col) for col in _CHILD_COLS) for c in children]
        self.executemany(_CHILD_UPSERT, rows)

    def get_parents(self, parent_ids: Sequence[str]) -> dict[str, ParentChunk]:
        """按 id 批量读取父块，返回 {parent_id: ParentChunk}；不存在的 id 直接缺省。"""
        unique = list(dict.fromkeys(parent_ids))
        result: dict[str, ParentChunk] = {}
        for start in range(0, len(unique), _SQLITE_MAX_PARAMS):
            batch = unique[start : start + _SQLITE_MAX_PARAMS]
            marks = ",".join("?" * len(batch))
            for row in self.fetchall(f"SELECT * FROM parent_chunks WHERE parent_id IN ({marks})", batch):
                result[row["parent_id"]] = _row_to_parent(row)
        return result

    def load_children(self, strategy: str, doc_id: str | None = None) -> list[ChildChunk]:
        """读取某策略（可选某文档）全部子块，用于启动时在本地重建 BM25。"""
        sql = "SELECT * FROM child_chunks WHERE strategy = ?"
        params: list[Any] = [strategy]
        if doc_id:
            sql += " AND doc_id = ?"
            params.append(doc_id)
        return [_row_to_child(r) for r in self.fetchall(sql + " ORDER BY chunk_id", params)]

    def delete_document(self, doc_id: str, strategy: str) -> None:
        """删除某文档某策略的全部父块（子块经外键级联删除），用于切分策略变更后重建。"""
        self.execute("DELETE FROM parent_chunks WHERE doc_id = ? AND strategy = ?", (doc_id, strategy))

    def get_index_counts(self) -> dict[str, Any]:
        """统计 SQLite 中父块与子块按策略分组计数及总计（用于 /health 就绪检查）。"""
        by_strategy = {
            "fixed": {"parent_chunks": 0, "child_chunks": 0},
            "parent_child": {"parent_chunks": 0, "child_chunks": 0},
        }
        for row in self.fetchall("SELECT strategy, COUNT(*) AS cnt FROM parent_chunks GROUP BY strategy"):
            if row["strategy"] in by_strategy:
                by_strategy[row["strategy"]]["parent_chunks"] = int(row["cnt"])
        for row in self.fetchall("SELECT strategy, COUNT(*) AS cnt FROM child_chunks GROUP BY strategy"):
            if row["strategy"] in by_strategy:
                by_strategy[row["strategy"]]["child_chunks"] = int(row["cnt"])
        return {
            "parent_chunks": sum(v["parent_chunks"] for v in by_strategy.values()),
            "child_chunks": sum(v["child_chunks"] for v in by_strategy.values()),
            "by_strategy": by_strategy,
        }

    def list_documents(self, strategy: str = "parent_child") -> list[dict[str, Any]]:
        """按策略聚合已入库文档清单（优先 parent_child；无数据时回退全表聚合）。"""
        sql = (
            "SELECT doc_id, company, fiscal_year, doc_type, "
            "MAX(page_end) AS page_count, COUNT(*) AS chunk_count "
            "FROM parent_chunks WHERE strategy = ? "
            "GROUP BY doc_id, company, fiscal_year, doc_type "
            "ORDER BY fiscal_year DESC, company, doc_type, doc_id"
        )
        rows = self.fetchall(sql, (strategy,))
        if not rows:
            rows = self.fetchall(
                "SELECT doc_id, company, fiscal_year, doc_type, "
                "MAX(page_end) AS page_count, COUNT(*) AS chunk_count "
                "FROM parent_chunks "
                "GROUP BY doc_id, company, fiscal_year, doc_type "
                "ORDER BY fiscal_year DESC, company, doc_type, doc_id"
            )
        return [
            {
                "doc_id": row["doc_id"],
                "company": row["company"],
                "fiscal_year": int(row["fiscal_year"]),
                "doc_type": row["doc_type"],
                "page_count": int(row["page_count"] or 0),
                "chunk_count": int(row["chunk_count"] or 0),
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
