"""离线建库编排与 CLI：按 (doc_id, strategy) 粒度做 SHA-256 指纹防重跑，支持 --dry-run 零费用测算。"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import ChunkStrategy, Settings, get_settings
from app.db.database import Database
from app.ingest.chunker import FixedWindowChunker, ParentChildChunker
from app.ingest.pdf_parser import parse_pdf
from app.ingest.tabular_parser import parse_tabular
from app.llm.embedding import BaseEmbeddingClient, SiliconFlowEmbeddingClient
from app.observability.traces import estimate_cost_cny
from app.retrieval.vector_store import ChromaVectorStore
from app.schemas.document import ChildChunk, ParentChunk

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "v1"
# 已知公司前缀映射（支持从 data/raw/byd_2025_ar.pdf 自动推断公司简称）
COMPANY_ALIASES = {"byd": "比亚迪", "mindray": "迈瑞医疗", "inovance": "汇川技术"}
_YEAR_RE = re.compile(r"(20\d{2})")


@dataclass(frozen=True)
class DocumentSpec:
    """待入库的单个源文件规格（PDF 或财务摘要附表）。"""

    path: Path
    doc_id: str
    doc_type: str  # "annual_report" | "financial_csv"
    company: str = ""
    fiscal_year: int = 2025
    page_map_path: Path | None = None


@dataclass
class DocStrategyStat:
    doc_id: str
    doc_type: str
    strategy: ChunkStrategy
    action: str  # "dry_run" | "indexed" | "skipped" | "sqlite_only"
    parent_count: int = 0
    child_count: int = 0
    total_chars: int = 0
    est_embed_tokens: int = 0
    actual_embed_tokens: int = 0


@dataclass
class BuildSummary:
    dry_run: bool
    strategies: list[ChunkStrategy]
    docs: list[DocStrategyStat] = field(default_factory=list)
    total_actual_embed_tokens: int = 0
    estimated_cost_cny: float = 0.0

    def totals_by_strategy(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for s in self.strategies:
            sub = [d for d in self.docs if d.strategy == s]
            out[s] = {
                "parents": sum(d.parent_count for d in sub),
                "children": sum(d.child_count for d in sub),
                "chars": sum(d.total_chars for d in sub),
                "est_embed_tokens": sum(d.est_embed_tokens for d in sub),
                "skipped_docs": sum(1 for d in sub if d.action == "skipped"),
            }
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def estimate_tokens_conservative(texts: list[str]) -> int:
    """保守估算 bge-m3 Token 数（非 ASCII 字符≈1.0 token，ASCII≈0.35 token），不加载本地分词器。"""
    total = 0.0
    for txt in texts:
        non_ascii = sum(1 for ch in txt if ord(ch) > 127)
        ascii_cnt = len(txt) - non_ascii
        total += non_ascii * 1.0 + ascii_cnt * 0.35
    return int(round(total))


def _strategy_fingerprint(file_sha: str, strategy: ChunkStrategy, model_id: str, embedded: bool) -> str:
    raw = f"{CHUNKER_VERSION}|{file_sha}|{strategy}|{model_id}|embedded={int(embedded)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "chunker_version": CHUNKER_VERSION, "strategies": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "strategies" not in data:
        return {"schema_version": 1, "chunker_version": CHUNKER_VERSION, "strategies": {}}
    return data


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def infer_pdf_spec(pdf_path: Path, page_map_path: Path | None = None) -> DocumentSpec:
    """按文件命名规范（如 byd_2025_ar.pdf）推断 doc_id、公司名与报告年度。"""
    stem = pdf_path.stem
    prefix = stem.split("_")[0].lower()
    company = COMPANY_ALIASES.get(prefix, prefix)
    m = _YEAR_RE.search(stem)
    year = int(m.group(1)) if m else 2025
    return DocumentSpec(
        path=pdf_path, doc_id=stem, doc_type="annual_report",
        company=company, fiscal_year=year, page_map_path=page_map_path,
    )


def discover_documents(
    raw_dir: Path = Path("data/raw"),
    tables_dir: Path = Path("data/tables"),
    pdf_paths: list[Path] | None = None,
    include_tables: bool = True,
    page_map_path: Path | None = None,
) -> list[DocumentSpec]:
    """发现待入库的 PDF 与财务摘要 CSV/XLSX 列表。"""
    specs: list[DocumentSpec] = []
    pdfs = pdf_paths if pdf_paths is not None else (sorted(raw_dir.glob("*.pdf")) if raw_dir.exists() else [])
    for p in pdfs:
        specs.append(infer_pdf_spec(p, page_map_path=page_map_path if len(pdfs) == 1 else None))
    if include_tables and tables_dir.exists():
        for ext in ("*.csv", "*.xlsx"):
            for p in sorted(tables_dir.glob(ext)):
                specs.append(DocumentSpec(path=p, doc_id=p.stem, doc_type="financial_csv"))
    return specs


def _parse_and_chunk(spec: DocumentSpec, strategies: list[ChunkStrategy]) -> dict[ChunkStrategy, tuple[list[ParentChunk], list[ChildChunk]]]:
    """单文档只解析一次 PDF，再分别产出所需的策略切片，避免重复解析 877 页耗时翻倍。"""
    out: dict[ChunkStrategy, tuple[list[ParentChunk], list[ChildChunk]]] = {}
    if spec.doc_type == "financial_csv":
        for st in strategies:
            out[st] = parse_tabular(spec.path, strategy=st, doc_id=spec.doc_id)
        return out
    pages = parse_pdf(spec.path, spec.doc_id, spec.company, spec.fiscal_year, spec.page_map_path)
    for st in strategies:
        chunker = FixedWindowChunker() if st == "fixed" else ParentChildChunker()
        out[st] = chunker.chunk(pages)
    return out


def _embed_with_progress(
    embedder: BaseEmbeddingClient,
    texts: list[str],
    doc_id: str,
    strategy: str,
    log_every: int = 200,
) -> tuple[list[list[float]], int]:
    """分片调用在线 Embedding 并每 log_every 条打印进度与累计 Token（<log_every 时单次调用保持一致）。"""
    if len(texts) <= log_every:
        t0 = time.perf_counter()
        res = embedder.embed(texts)
        logger.info("[%s | %s] Embedding 完成：%d/%d (tokens=%d, %.1fs)", doc_id, strategy, len(texts), len(texts), res.embed_tokens, time.perf_counter() - t0)
        return res.vectors, res.embed_tokens

    vectors: list[list[float]] = []
    total_tokens = 0
    t0 = time.perf_counter()
    total = len(texts)
    for start in range(0, total, log_every):
        sub = texts[start : start + log_every]
        res = embedder.embed(sub)
        vectors.extend(res.vectors)
        total_tokens += res.embed_tokens
        done = min(start + len(sub), total)
        logger.info(
            "[%s | %s] Embedding 进度：%d/%d (累计 tokens=%d, %.1fs)",
            doc_id, strategy, done, total, total_tokens, time.perf_counter() - t0,
        )
    return vectors, total_tokens


def build_indexes(
    specs: list[DocumentSpec],
    settings: Settings,
    strategies: list[ChunkStrategy],
    *,
    dry_run: bool = False,
    skip_embed: bool = False,
    embedder: BaseEmbeddingClient | None = None,
) -> BuildSummary:
    """核心建库流程：dry_run 零副作用测算；正式模式按 (doc_id, strategy) 增量防重跑。"""
    summary = BuildSummary(dry_run=dry_run, strategies=list(strategies))
    if not specs:
        return summary

    if dry_run:
        for spec in specs:
            by_st = _parse_and_chunk(spec, strategies)
            for st in strategies:
                parents, children = by_st[st]
                chars = sum(c.char_count for c in children)
                est_tok = estimate_tokens_conservative([c.content for c in children])
                summary.docs.append(
                    DocStrategyStat(spec.doc_id, spec.doc_type, st, "dry_run", len(parents), len(children), chars, est_tok)
                )
        total_est = sum(d.est_embed_tokens for d in summary.docs)
        summary.estimated_cost_cny = estimate_cost_cny(settings, embed_tokens=total_est)
        return summary

    active_embedder = None if skip_embed else (embedder or SiliconFlowEmbeddingClient.from_settings(settings))
    model_id = active_embedder.model_id if active_embedder else "none"

    db = Database(settings.sqlite_db_path)
    db.init_schema()
    store = None if skip_embed else ChromaVectorStore(settings.chroma_persist_dir)
    manifest_path = Path(settings.index_manifest_path)
    manifest = _load_manifest(manifest_path)

    try:
        # 仅针对本次选定策略检查模型变更，避免重置另一套策略集合
        for st in strategies:
            st_meta = manifest["strategies"].setdefault(st, {"embedding_model": model_id, "documents": {}})
            if not skip_embed and st_meta.get("embedding_model") != model_id:
                logger.info("策略 %s 的 Embedding 模型由 %s 变更为 %s，清空重建该策略向量集合", st, st_meta.get("embedding_model"), model_id)
                assert store is not None
                store.reset(st)
                st_meta["embedding_model"] = model_id
                st_meta["documents"] = {}

        for spec in specs:
            file_sha = sha256_file(spec.path)
            pending: list[ChunkStrategy] = []
            for st in strategies:
                st_docs = manifest["strategies"][st]["documents"]
                fp = _strategy_fingerprint(file_sha, st, model_id, embedded=not skip_embed)
                cached = st_docs.get(spec.doc_id)
                sqlite_ok = len(db.load_children(st, doc_id=spec.doc_id)) > 0
                chroma_ok = True if skip_embed else (store is not None and store.count_by_doc(st, spec.doc_id) > 0)
                if cached and cached.get("fingerprint") == fp and sqlite_ok and chroma_ok:
                    logger.info("[%s | %s] 指纹与索引校验命中，已跳过重跑", spec.doc_id, st)
                    summary.docs.append(
                        DocStrategyStat(
                            spec.doc_id, spec.doc_type, st, "skipped",
                            int(cached.get("parent_count", 0)), int(cached.get("child_count", 0)),
                        )
                    )
                else:
                    pending.append(st)

            if not pending:
                continue

            logger.info("正在解析与切片 %s（待处理策略：%s）...", spec.doc_id, ", ".join(pending))
            t_parse = time.perf_counter()
            by_st = _parse_and_chunk(spec, pending)
            logger.info("%s 解析与切片完成（%.1fs）", spec.doc_id, time.perf_counter() - t_parse)
            for st in pending:
                t_st = time.perf_counter()
                parents, children = by_st[st]
                logger.info("[%s | %s] 开始入库：parents=%d, children=%d ...", spec.doc_id, st, len(parents), len(children))
                # 按 (doc_id, strategy) 精确清理旧数据，不碰另一套策略与其他文档
                db.delete_document(spec.doc_id, st)
                if store is not None:
                    store.delete_document(st, spec.doc_id)

                db.upsert_parents(parents, st)
                db.upsert_children(children)

                actual_tokens = 0
                if active_embedder is not None and store is not None and children:
                    vectors, actual_tokens = _embed_with_progress(
                        active_embedder, [c.content for c in children], spec.doc_id, st
                    )
                    store.upsert(st, children, vectors)
                    summary.total_actual_embed_tokens += actual_tokens

                fp = _strategy_fingerprint(file_sha, st, model_id, embedded=not skip_embed)
                manifest["strategies"][st]["documents"][spec.doc_id] = {
                    "file_sha256": file_sha,
                    "fingerprint": fp,
                    "parent_count": len(parents),
                    "child_count": len(children),
                }
                _save_manifest(manifest_path, manifest)

                chars = sum(c.char_count for c in children)
                est_tok = estimate_tokens_conservative([c.content for c in children])
                action = "sqlite_only" if skip_embed else "indexed"
                logger.info(
                    "[%s | %s] 已完成并落盘 manifest（action=%s, children=%d, actual_tokens=%d, 耗时=%.1fs）",
                    spec.doc_id, st, action, len(children), actual_tokens, time.perf_counter() - t_st,
                )
                summary.docs.append(
                    DocStrategyStat(spec.doc_id, spec.doc_type, st, action, len(parents), len(children), chars, est_tok, actual_tokens)
                )

        summary.estimated_cost_cny = estimate_cost_cny(settings, embed_tokens=summary.total_actual_embed_tokens)
        return summary
    finally:
        db.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="finreport-rag 离线解析切片与增量建库 CLI")
    parser.add_argument("--strategy", choices=("fixed", "parent_child", "all"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="仅解析切片与测算 Token/费用，不写库不调 API")
    parser.add_argument("--skip-embed", action="store_true", help="仅写入 SQLite，不调用在线 Embedding")
    parser.add_argument("--no-tables", action="store_true", help="忽略 data/tables 下的财务摘要 CSV/XLSX")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--tables-dir", type=Path, default=Path("data/tables"))
    parser.add_argument("--pdf", type=Path, action="append", default=None, help="指定单个或多个 PDF 路径")
    parser.add_argument("--page-map", type=Path, default=None, help="单样张 PDF 对应的原始页码映射 JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    settings = get_settings()
    strategies: list[ChunkStrategy] = ["fixed", "parent_child"] if args.strategy == "all" else [args.strategy]
    specs = discover_documents(
        raw_dir=args.raw_dir, tables_dir=args.tables_dir,
        pdf_paths=args.pdf, include_tables=not args.no_tables, page_map_path=args.page_map,
    )
    summary = build_indexes(specs, settings, strategies, dry_run=args.dry_run, skip_embed=args.skip_embed)

    mode_label = "DRY-RUN（0 API / 0 落库）" if args.dry_run else ("SQLITE-ONLY（0 API）" if args.skip_embed else "INDEXED")
    print(f"\n=== build_index 汇总 [{mode_label}] ===")
    for d in summary.docs:
        print(f"  {d.doc_id:22s} | {d.strategy:12s} | {d.action:11s} | parents={d.parent_count:4d} | children={d.child_count:4d} | est_tokens={d.est_embed_tokens:7d}")
    print("\n--- 按策略汇总 ---")
    for st, agg in summary.totals_by_strategy().items():
        print(f"  {st:12s}: parents={agg['parents']:5d} | children={agg['children']:5d} | chars={agg['chars']:8d} | est_embed_tokens={agg['est_embed_tokens']:8d} | skipped={agg['skipped_docs']}")
    total_est = sum(d.est_embed_tokens for d in summary.docs)
    print(f"\n合计估算 embed_tokens: {total_est:,}（配置单价 ¥{settings.embedding_price_per_1m_cny}/1M tokens → 估算 ¥{summary.estimated_cost_cny:.6f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
