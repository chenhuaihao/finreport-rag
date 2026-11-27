"""4 组消融评测主入口：支持 Dev/Test 隔离锁门禁、省预算模式、同源 CSV/跨页表命中判定与全链路费用核算。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.core.config import MODE_SPECS, ConfigMode, Settings
from app.db.database import Database
from app.llm.client import BaseChatClient, DeepSeekChatClient
from app.llm.embedding import BaseEmbeddingClient, EmbeddingResult, SiliconFlowEmbeddingClient
from app.observability.traces import STAGE_COLUMNS, estimate_cost_cny, percentile_nearest_rank
from app.retrieval.bm25_index import BM25Index
from app.retrieval.pipeline import QAPipeline
from app.retrieval.reranker import BaseReranker, SiliconFlowReranker
from app.retrieval.vector_store import ChromaVectorStore
from app.schemas.qa import QARequest, RetrievedChunk
from eval.llm_judge import PROMPT_VERSION, BaseLLMJudge, DeepSeekLLMJudge, JudgeVerdict, refused_verdict
from eval.validate_datasets import DEFAULT_LOCK_PATH, EvalItem, GoldEvidence, compute_file_sha256, verify_test_lock

# 预算估算保守均值（仅用于 --dry-run 事前费用测算，真实运行全部按 API 实际 usage 核算）
_DRY_QA_PROMPT_TOKENS = 2500
_DRY_QA_COMPLETION_TOKENS = 250
_DRY_JUDGE_PROMPT_TOKENS = 3000
_DRY_JUDGE_COMPLETION_TOKENS = 200

_WS_RE = re.compile(r"\s+")


class CachingEmbedder(BaseEmbeddingClient):
    """单次评测跨配置复用 Query Embedding，避免 Config A~D 对同一问题重复向量化计费。"""

    def __init__(self, inner: BaseEmbeddingClient) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self._cache: dict[str, list[float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def embed(self, texts: list[str]) -> EmbeddingResult:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        tokens = 0
        if missing:
            self.cache_misses += len(missing)
            res = self.inner.embed(missing)
            tokens = res.embed_tokens
            for txt, vec in zip(missing, res.vectors):
                self._cache[txt] = vec
        self.cache_hits += sum(1 for t in texts if t not in missing)
        return EmbeddingResult(vectors=[self._cache[t] for t in texts], embed_tokens=tokens)


def normalize_text(text: str) -> str:
    """去除换行与字距空白，使 PDF 排版与 Markdown/CSV 文本可直接子串比对。"""
    return _WS_RE.sub("", text)


def match_evidence(chunk: RetrievedChunk, ev: GoldEvidence) -> bool:
    """判定检索父块是否精确覆盖目标证据（兼容跨页合并表与同源财务 CSV source_doc_id/千分位）。"""
    allowed_docs = {chunk.doc_id}
    source_doc_id = (chunk.metadata or {}).get("source_doc_id")
    if source_doc_id:
        allowed_docs.add(str(source_doc_id))
    if ev.doc_id not in allowed_docs:
        return False
    if not (chunk.page_no <= ev.page_no <= chunk.page_end):
        return False

    norm_chunk = normalize_text(chunk.content)
    norm_ev = normalize_text(ev.key_snippet)
    if norm_ev in norm_chunk:
        return True
    # 兼容 CSV 原行无千分位逗号 vs 指标卡千分位展示的差异
    return norm_ev.replace(",", "") in norm_chunk.replace(",", "")


def evaluate_retrieval_hit(
    chunks: list[RetrievedChunk],
    evidences: list[GoldEvidence],
    top_k: int = 5,
) -> tuple[bool, int | None, int]:
    """返回 Top-k 内 (是否命中任一黄金证据, 首个命中名次 1-based, 覆盖证据条数)。"""
    top = chunks[:top_k]
    first_rank: int | None = None
    for rank, chunk in enumerate(top, start=1):
        if any(match_evidence(chunk, ev) for ev in evidences):
            first_rank = rank
            break
    matched_count = sum(1 for ev in evidences if any(match_evidence(ch, ev) for ch in top))
    return first_rank is not None, first_rank, matched_count


def _is_pdf_complex_table_item(item: EvalItem) -> bool:
    return item.question_type == "table_numeric" and all(e.evidence_type == "table" for e in item.gold_evidences)


def parse_configs(raw: str) -> list[ConfigMode]:
    """解析 a,b,c,d 或 config_a,config_b 为有序去重 ConfigMode 列表。"""
    out: list[ConfigMode] = []
    for part in raw.split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        mode = tok if tok.startswith("config_") else f"config_{tok}"
        if mode not in MODE_SPECS:
            raise ValueError(f"非法评测配置 {part!r}，可选：a, b, c, d（或 config_a~config_d）")
        if mode not in out:
            out.append(mode)  # type: ignore[arg-type]
    if not out:
        raise ValueError("至少需要指定一个评测配置（如 --configs a,b,c,d）")
    return out


def compute_metrics(
    records: list[dict[str, Any]],
    *,
    mode: ConfigMode,
    did_generate: bool,
    did_judge: bool,
) -> dict[str, Any]:
    """按交接文档精确分母计算单组消融指标、Avg/P95 分段耗时与真实成本。"""
    ans = [r for r in records if r["question_type"] != "unanswerable"]
    tbl = [r for r in records if r["question_type"] == "table_numeric"]
    pdf_tbl = [r for r in tbl if r.get("is_pdf_complex_table")]
    unans = [r for r in records if r["question_type"] == "unanswerable"]

    n_total = len(records)
    n_ans = len(ans)
    n_tbl = len(tbl)
    n_pdf_tbl = len(pdf_tbl)
    n_unans = len(unans)

    page_hit = round(sum(1 for r in ans if r["page_hit"]) / n_ans, 4) if n_ans else 0.0
    mrr = round(sum((1.0 / r["first_hit_rank"]) if r["first_hit_rank"] else 0.0 for r in ans) / n_ans, 4) if n_ans else 0.0
    table_hit = round(sum(1 for r in tbl if r["page_hit"]) / n_tbl, 4) if n_tbl else 0.0
    pdf_table_hit = round(sum(1 for r in pdf_tbl if r["page_hit"]) / n_pdf_tbl, 4) if n_pdf_tbl else 0.0

    # 省预算模式下 Config B 既无 Rerank 阈值门控也无 LLM 生成，不具备拒答信号，必须标 N/A (budget)
    can_refuse = did_generate or MODE_SPECS[mode].use_rerank
    refusal_acc = (round(sum(1 for r in unans if r["refused"]) / n_unans, 4) if n_unans else None) if can_refuse else None
    false_refusal = (round(sum(1 for r in ans if r["refused"]) / n_ans, 4) if n_ans else None) if can_refuse else None

    if did_judge and n_ans:
        faith = round(sum(r["judge"]["faithfulness"] for r in ans) / n_ans, 4)
        corr = round(sum(r["judge"]["correctness"] for r in ans) / n_ans, 4)
        answered = [r for r in ans if not r["refused"]]
        faith_answered = round(sum(r["judge"]["faithfulness"] for r in answered) / len(answered), 4) if answered else None
        judge_parse_errors = sum(1 for r in ans if r["judge"].get("parse_error"))
    else:
        faith, corr, faith_answered, judge_parse_errors = None, None, None, 0

    timings_summary = {
        col: {
            "avg_ms": round(sum(r["timings"][col] for r in records) / n_total, 2) if n_total else 0.0,
            "p95_ms": round(percentile_nearest_rank([r["timings"][col] for r in records], 95), 2),
        }
        for col in STAGE_COLUMNS
    }

    qa_cost = sum(r["qa_usage"]["estimated_cost_cny"] for r in records)
    judge_cost = sum((r["judge"] or {}).get("estimated_cost_cny", 0.0) for r in records)
    total_cost = qa_cost + judge_cost
    return {
        "config_mode": mode,
        "did_generate": did_generate,
        "did_judge": did_judge,
        "can_refuse": can_refuse,
        "counts": {
            "total": n_total,
            "answerable": n_ans,
            "table_numeric": n_tbl,
            "pdf_complex_table": n_pdf_tbl,
            "unanswerable": n_unans,
        },
        "metrics": {
            "page_hit_at_5": page_hit,
            "mrr_at_5": mrr,
            "table_hit_at_5": table_hit,
            "pdf_table_hit_at_5": pdf_table_hit,
            "refusal_acc": refusal_acc,
            "false_refusal_rate": false_refusal,
            "faithfulness": faith,
            "faithfulness_answered_only": faith_answered,
            "correctness": corr,
        },
        "reliability": {
            "rerank_degraded_count": sum(1 for r in records if r["rerank_degraded"]),
            "vector_degraded_count": sum(1 for r in records if r["vector_degraded"]),
            "citation_missing_count": sum(1 for r in records if r.get("citation_missing")),
            "judge_parse_errors": judge_parse_errors,
        },
        "timings": timings_summary,
        "tokens": {
            "embed_tokens": int(sum(r["qa_usage"]["embed_tokens"] for r in records)),
            "qa_prompt_tokens": int(sum(r["qa_usage"]["prompt_tokens"] for r in records)),
            "qa_completion_tokens": int(sum(r["qa_usage"]["completion_tokens"] for r in records)),
            "rerank_calls": int(sum(r["qa_usage"]["rerank_calls"] for r in records)),
            "judge_prompt_tokens": int(sum((r["judge"] or {}).get("prompt_tokens", 0) for r in records)),
            "judge_completion_tokens": int(sum((r["judge"] or {}).get("completion_tokens", 0) for r in records)),
        },
        "cost": {
            "qa_cost_cny": round(qa_cost, 6),
            "judge_cost_cny": round(judge_cost, 6),
            "total_cost_cny": round(total_cost, 6),
            "avg_cost_cny": round(total_cost / n_total, 8) if n_total else 0.0,
        },
    }


def evaluate_config(
    items: list[EvalItem],
    pipeline: QAPipeline,
    mode: ConfigMode,
    *,
    budget_mode: bool,
    filter_company: bool,
    judge: BaseLLMJudge | None,
    skip_judge: bool,
    persist_trace: bool,
    retrieval_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """执行单组配置的逐题评测，返回 (逐题明细列表, 聚合指标字典)。"""
    should_generate = False if retrieval_only else ((not budget_mode) or (mode in ("config_a", "config_d")))
    should_judge = should_generate and (not skip_judge) and (judge is not None)
    records: list[dict[str, Any]] = []

    for item in items:
        req = QARequest(
            query=item.query,
            company=item.company if filter_company else None,
            fiscal_year=item.fiscal_year if filter_company else None,
            config_mode=mode,
        )
        resp = pipeline.answer(req, generate=should_generate, persist_trace=persist_trace)

        is_ans = item.question_type != "unanswerable"
        if is_ans:
            page_hit, first_rank, matched_ev = evaluate_retrieval_hit(resp.chunks, item.gold_evidences)
            verdict: JudgeVerdict | None = (
                (refused_verdict() if resp.refused else judge.judge(item.query, item.gold_answer, resp.answer, [c.content for c in resp.chunks]))
                if should_judge and judge is not None
                else None
            )
        else:
            page_hit, first_rank, matched_ev = False, None, 0
            verdict = None

        judge_dict = verdict.model_dump() if verdict is not None else None
        total_item_cost = resp.usage.estimated_cost_cny + (verdict.estimated_cost_cny if verdict else 0.0)
        records.append({
            "id": item.id,
            "split": item.split,
            "config_mode": mode,
            "company": item.company,
            "fiscal_year": item.fiscal_year,
            "question_type": item.question_type,
            "is_pdf_complex_table": _is_pdf_complex_table_item(item),
            "query": item.query,
            "gold_answer": item.gold_answer,
            "model_answer": resp.answer,
            "refused": resp.refused,
            "rerank_degraded": resp.rerank_degraded,
            "vector_degraded": resp.vector_degraded,
            "citation_missing": resp.citation_missing,
            "top1_rerank_score": resp.top1_rerank_score,
            "page_hit": page_hit,
            "first_hit_rank": first_rank,
            "matched_evidences": matched_ev,
            "total_evidences": len(item.gold_evidences),
            "chunks": [c.model_dump() for c in resp.chunks],
            "citations": [c.model_dump() for c in resp.citations],
            "timings": resp.timings.model_dump(),
            "qa_usage": resp.usage.model_dump(),
            "judge": judge_dict,
            "total_cost_cny": round(total_item_cost, 8),
        })

    summary = compute_metrics(records, mode=mode, did_generate=should_generate, did_judge=should_judge)
    return records, summary


def _estimate_query_embed_tokens(queries: list[str]) -> int:
    """保守估算查询向量 Token（非 ASCII≈1.0 token，ASCII≈0.35 token）。"""
    total = 0.0
    for q in queries:
        non_ascii = sum(1 for ch in q if ord(ch) > 127)
        ascii_cnt = len(q) - non_ascii
        total += non_ascii * 1.0 + ascii_cnt * 0.35
    return int(round(total))


def estimate_dry_run_cost(
    items: list[EvalItem],
    configs: list[ConfigMode],
    settings: Settings,
    *,
    budget_mode: bool,
    skip_judge: bool,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    """全离线预估评测 API 调用数与人民币费用（0 外部请求）。"""
    n_total = len(items)
    n_ans = sum(1 for it in items if it.question_type != "unanswerable")
    unique_queries = list(dict.fromkeys(it.query for it in items))
    est_embed_tokens = _estimate_query_embed_tokens(unique_queries)
    embed_cost = estimate_cost_cny(settings, embed_tokens=est_embed_tokens)

    per_config: list[dict[str, Any]] = []
    for idx, mode in enumerate(configs):
        will_gen = False if retrieval_only else ((not budget_mode) or (mode in ("config_a", "config_d")))
        will_judge = will_gen and (not skip_judge)
        use_rerank = MODE_SPECS[mode].use_rerank

        rerank_calls = n_total if use_rerank else 0
        qa_calls = n_total if will_gen else 0
        judge_calls = n_ans if will_judge else 0
        qa_in = qa_calls * _DRY_QA_PROMPT_TOKENS
        qa_out = qa_calls * _DRY_QA_COMPLETION_TOKENS
        j_in = judge_calls * _DRY_JUDGE_PROMPT_TOKENS
        j_out = judge_calls * _DRY_JUDGE_COMPLETION_TOKENS
        cfg_embed_tok = est_embed_tokens if idx == 0 else 0

        cost = estimate_cost_cny(
            settings,
            prompt_tokens=qa_in + j_in,
            completion_tokens=qa_out + j_out,
            embed_tokens=cfg_embed_tok,
            rerank_calls=rerank_calls,
        )
        per_config.append({
            "config_mode": mode,
            "mode_label": "完整生成+Judge" if will_judge else ("仅生成" if will_gen else "仅检索"),
            "embed_calls": len(unique_queries) if idx == 0 else 0,
            "rerank_calls": rerank_calls,
            "qa_calls": qa_calls,
            "judge_calls": judge_calls,
            "est_cost_cny": cost,
        })

    grand_cost = round(sum(c["est_cost_cny"] for c in per_config), 6)
    return {
        "n_total": n_total,
        "n_answerable": n_ans,
        "n_unique_queries": len(unique_queries),
        "est_embed_tokens": est_embed_tokens,
        "embed_cost_cny": embed_cost,
        "per_config": per_config,
        "total_calls": {
            "embed": len(unique_queries),
            "rerank": sum(c["rerank_calls"] for c in per_config),
            "qa_llm": sum(c["qa_calls"] for c in per_config),
            "judge_llm": sum(c["judge_calls"] for c in per_config),
        },
        "total_cost_cny": grand_cost,
    }


def _fmt_pct(val: float | None, na_label: str) -> str:
    return f"{val:.1%}" if val is not None else na_label


def render_summary_markdown(
    *,
    split: str,
    summaries: list[dict[str, Any]],
    settings: Settings,
    filter_company: bool,
    budget_mode: bool,
    seed: int,
    test_sha256: str = "",
    retrieval_only: bool = False,
) -> str:
    """生成可直接纳入项目汇报/README 的消融评测 Markdown 汇总表与小样本说明。"""
    counts = summaries[0]["counts"] if summaries else {}
    lines = [
        f"# 消融评测汇总报告（{split.upper()} 集）",
        "",
        f"- **评测日期**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **评测集合**：`{split}`（总题数 `{counts.get('total', 0)}`，可回答 `$N_{{ans}}={counts.get('answerable', 0)}`」，`table_numeric={counts.get('table_numeric', 0)}` / 纯PDF复杂表 `{counts.get('pdf_complex_table', 0)}`，`unanswerable={counts.get('unanswerable', 0)}`）",
    ]
    if test_sha256:
        lines.append(f"- **Test 锁定哈希**：`{test_sha256}`（已通过 `TEST_SET_LOCK.sha256` 校验）")
    lines.extend([
        f"- **运行参数**：`budget_mode={budget_mode}` · `retrieval_only={retrieval_only}` · `filter_company={filter_company}` · `seed={seed}` · `Judge={PROMPT_VERSION}`",
        f"- **模型与超参**：LLM `{settings.deepseek_model}` · Embed `{settings.embedding_model}` · Rerank `{settings.rerank_model}` (`threshold={settings.rerank_score_threshold}`, `rrf_k={settings.rrf_k}`, `top_k={settings.bm25_top_k}/{settings.vector_top_k}->{settings.rrf_top_k}->{settings.final_top_k}`, `max_ctx={settings.max_context_chars}`)",
        "",
        "## 一、4 组消融核心指标对比",
        "",
        "| 配置 | 切分策略 | 重排 | Page Hit@5 | MRR@5 | Table Hit@5 (PDF表) | Refusal Acc | False Refusal | Faithfulness | Correctness | 总费用 (CNY) |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for s in summaries:
        mode = s["config_mode"]
        spec = MODE_SPECS[mode]
        m = s["metrics"]
        na_reason = "N/A (retrieval)" if retrieval_only else ("N/A (budget)" if not s["did_generate"] else "N/A (skip-judge)")
        ref_na = "N/A (retrieval)" if retrieval_only else "N/A (budget)"
        tbl_str = f"{m['table_hit_at_5']:.1%} ({m['pdf_table_hit_at_5']:.1%})"
        lines.append(
            f"| `{mode}` | {spec.strategy} | {'✓' if spec.use_rerank else '✗'} | "
            f"{m['page_hit_at_5']:.1%} | {m['mrr_at_5']:.4f} | {tbl_str} | "
            f"{_fmt_pct(m['refusal_acc'], ref_na)} | {_fmt_pct(m['false_refusal_rate'], ref_na)} | "
            f"{_fmt_pct(m['faithfulness'], na_reason)} | {_fmt_pct(m['correctness'], na_reason)} | "
            f"¥{s['cost']['total_cost_cny']:.4f} |"
        )

    lines.extend([
        "",
        "## 二、分段耗时 Avg / P95（ms）与成本明细",
        "",
        "| 配置 | BM25 Avg/P95 | Embed Avg/P95 | Vector Avg/P95 | Rerank Avg/P95 | LLM Avg/P95 | Total Avg/P95 | 单题均费 | 降级(Rerank/Vec) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |",
    ])
    for s in summaries:
        t = s["timings"]
        rel = s["reliability"]
        fmt_st = lambda col: f"{t[col]['avg_ms']:.1f} / {t[col]['p95_ms']:.1f}"
        lines.append(
            f"| `{s['config_mode']}` | {fmt_st('bm25_ms')} | {fmt_st('embed_ms')} | {fmt_st('vector_ms')} | "
            f"{fmt_st('rerank_ms')} | {fmt_st('llm_ms')} | {fmt_st('total_ms')} | "
            f"¥{s['cost']['avg_cost_cny']:.6f} | {rel['rerank_degraded_count']} / {rel['vector_degraded_count']} |"
        )

    grand_cost = sum(s["cost"]["total_cost_cny"] for s in summaries)
    lines.extend([
        "",
        f"**本轮评测累计估算总费用**：`¥{grand_cost:.6f}`",
        "",
        "> **小样本统计诚实声明**：`dev`（N=20，单题权重 5.0%）与冻结 `test`（N=40，单题权重 2.5%）均为中小规模专项评测集，指标对比仅反映当前 3 份年报语料与题型下的趋势性差异，不主张大样本统计显著性。",
    ])
    return "\n".join(lines) + "\n"


def _build_runtime(
    settings: Settings,
    configs: list[ConfigMode],
    *,
    budget_mode: bool,
    skip_judge: bool,
    retrieval_only: bool = False,
) -> tuple[Database, QAPipeline, BaseLLMJudge | None]:
    """初始化真实运行所需的 SQLite / BM25 / Chroma 与在线客户端，空向量库提前快速失败。"""
    db_path = Path(settings.sqlite_db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite 数据库不存在：{db_path}，请先运行 build_index")
    db = Database(db_path)
    try:
        store = ChromaVectorStore(settings.chroma_persist_dir)
        strategies = sorted({MODE_SPECS[m].strategy for m in configs})
        indexes: dict[str, BM25Index] = {}
        for st in strategies:
            children = db.load_children(st)
            if not children:
                raise RuntimeError(f"SQLite 中策略 {st!r} 无子块数据，请先运行 build_index")
            if store.count(st) == 0:
                raise RuntimeError(f"Chroma 集合 {st!r} 为空，请先运行 build_index 写入向量后再执行在线评测")
            indexes[st] = BM25Index(children)

        need_llm = (not retrieval_only) and any((not budget_mode) or (m in ("config_a", "config_d")) for m in configs)
        need_rerank = any(MODE_SPECS[m].use_rerank for m in configs)

        embedder: BaseEmbeddingClient = CachingEmbedder(SiliconFlowEmbeddingClient.from_settings(settings))
        llm_client: BaseChatClient = (
            DeepSeekChatClient.from_settings(settings)
            if need_llm
            else _UnusedChatClient()
        )
        reranker: BaseReranker | None = SiliconFlowReranker.from_settings(settings) if need_rerank else None
        pipeline = QAPipeline(settings, db, indexes, store, embedder, llm_client, reranker)
        judge: BaseLLMJudge | None = DeepSeekLLMJudge(llm_client, settings) if (need_llm and not skip_judge) else None
        return db, pipeline, judge
    except Exception:
        db.close()
        raise


class _UnusedChatClient(BaseChatClient):
    """仅检索运行时的占位对话客户端：误触发立即报错。"""

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> Any:
        raise RuntimeError("当前仅检索模式不允许触发对话大模型调用")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="finreport-rag 4 组消融评测主脚本")
    parser.add_argument("--split", choices=("dev", "test"), required=True, help="评测数据集（test 前强制校验锁）")
    parser.add_argument("--configs", default="a,b,c,d", help="逗号分隔的配置，如 a,b,c,d 或 config_d")

    budget_grp = parser.add_mutually_exclusive_group()
    budget_grp.add_argument("--budget-mode", dest="budget_mode", action="store_true", help="省预算模式（默认：B/C 仅检索，A/D 完整生成+Judge）")
    budget_grp.add_argument("--full", dest="budget_mode", action="store_false", help="全量模式（4 组均执行生成与 Judge）")
    parser.set_defaults(budget_mode=True)

    filter_grp = parser.add_mutually_exclusive_group()
    filter_grp.add_argument("--filter-company", dest="filter_company", action="store_true", help="按题目公司与年度做元数据过滤（默认开启）")
    filter_grp.add_argument("--no-company-filter", dest="filter_company", action="store_false", help="关闭元数据过滤，全库混检")
    parser.set_defaults(filter_company=True)

    parser.add_argument("--retrieval-only", action="store_true", help="所有配置均仅跑检索与重排（0 DeepSeek 调用），用于 Dev 检索摸底")
    parser.add_argument("--skip-judge", action="store_true", help="跳过 LLM Judge 判分（Dev 检索调参省费用）")
    parser.add_argument("--dry-run", action="store_true", help="仅预估调用次数与人民币费用，0 外部 API 请求")
    parser.add_argument("--limit", type=int, default=0, help="小样本试跑前 N 题（0 表示全量）")
    parser.add_argument("--record-traces", action="store_true", help="评测同时写入 SQLite query_traces（默认关闭防污染）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-dir", type=Path, default=Path("eval/datasets"))
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--output-dir", type=Path, default=None, help="自定义结果输出目录（默认 eval/results/<split>_<ts>）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dataset_path = args.dataset_dir / f"{args.split}.json"
    test_sha256 = ""

    # 防泄漏硬门禁：只要涉及 Test 集，在任何建库/请求前先校验 SHA-256 锁
    if args.split == "test":
        ok, msg = verify_test_lock(dataset_path, args.lock_file)
        if not ok:
            print(f"❌ {msg}", file=sys.stderr)
            return 1
        test_sha256 = compute_file_sha256(dataset_path)
        print(f"✅ {msg}")

    if not dataset_path.exists():
        print(f"❌ 评测集文件不存在：{dataset_path}", file=sys.stderr)
        return 1

    configs = parse_configs(args.configs)
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    items = [EvalItem.model_validate(obj) for obj in raw_items]
    if args.limit > 0:
        items = items[: args.limit]

    settings = Settings.from_env()
    if args.dry_run:
        est = estimate_dry_run_cost(
            items, configs, settings,
            budget_mode=args.budget_mode, skip_judge=args.skip_judge, retrieval_only=args.retrieval_only,
        )
        print(
            f"[DRY-RUN] split={args.split} | 题数={est['n_total']} (可回答={est['n_answerable']}) | "
            f"唯一查询={est['n_unique_queries']} | budget_mode={args.budget_mode} | "
            f"retrieval_only={args.retrieval_only} | skip_judge={args.skip_judge} | "
            f"filter_company={args.filter_company}"
        )
        for row in est["per_config"]:
            print(
                f"  - {row['config_mode']} ({row['mode_label']}): "
                f"embed={row['embed_calls']}次, rerank={row['rerank_calls']}次, "
                f"qa={row['qa_calls']}次, judge={row['judge_calls']}次 | 估算=¥{row['est_cost_cny']:.6f}"
            )
        tot = est["total_calls"]
        print(
            f"合计预估调用：Embed={tot['embed']}次 (~{est['est_embed_tokens']} tokens), "
            f"Rerank={tot['rerank']}次, QA_LLM={tot['qa_llm']}次, Judge_LLM={tot['judge_llm']}次 | "
            f"总估算费用=¥{est['total_cost_cny']:.6f}"
        )
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or Path("eval/results") / f"{args.split}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    db, pipeline, judge = _build_runtime(
        settings, configs, budget_mode=args.budget_mode, skip_judge=args.skip_judge, retrieval_only=args.retrieval_only
    )
    summaries: list[dict[str, Any]] = []
    try:
        for mode in configs:
            records, summary = evaluate_config(
                items,
                pipeline,
                mode,
                budget_mode=args.budget_mode,
                filter_company=args.filter_company,
                judge=judge,
                skip_judge=args.skip_judge,
                persist_trace=args.record_traces,
                retrieval_only=args.retrieval_only,
            )
            summaries.append(summary)
            detail_path = out_dir / f"details_{mode}.jsonl"
            detail_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
            detail_path.write_bytes(detail_body.encode("utf-8"))
    finally:
        db.close()

    summary_md = render_summary_markdown(
        split=args.split,
        summaries=summaries,
        settings=settings,
        filter_company=args.filter_company,
        budget_mode=args.budget_mode,
        seed=args.seed,
        test_sha256=test_sha256,
        retrieval_only=args.retrieval_only,
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_bytes(summary_md.encode("utf-8"))
    print(f"✅ 评测完成，结果已输出至 {out_dir}")
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
