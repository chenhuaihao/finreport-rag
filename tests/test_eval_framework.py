"""第 2 周评测框架全离线单元测试（0 外部网络请求，0 API 费用）。"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from app.core.config import ConfigMode, Settings
from app.llm.client import BaseChatClient, ChatResult
from app.schemas.qa import QARequest, RetrievedChunk
from eval.calibrate_judge import BLIND_COLUMNS, compute_agreement_and_kappa, export_blind_set, score_calibration
from eval.llm_judge import DeepSeekLLMJudge, refused_verdict
from eval.run_eval import (
    CachingEmbedder,
    evaluate_config,
    main as run_eval_main,
    match_evidence,
    render_summary_markdown,
)
from eval.validate_datasets import EvalItem, GoldEvidence, verify_test_lock


class SequenceChatClient(BaseChatClient):
    """按预设序列返回回复，用于测试 Judge 正常解析、重试与连续解析失败。"""

    def __init__(self, responses: list[str], prompt_tokens: int = 800, completion_tokens: int = 120) -> None:
        self._responses = list(responses)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> ChatResult:
        self.calls.append(messages)
        text = self._responses.pop(0) if self._responses else ""
        return ChatResult(text=text, prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens, model="fake-judge")


def test_verify_test_lock_pass_and_tamper(tmp_path: Path) -> None:
    test_file = tmp_path / "test.json"
    lock_file = tmp_path / "TEST_SET_LOCK.sha256"
    payload = b'[{"id": "t1"}]\n'
    test_file.write_bytes(payload)

    import hashlib

    digest = hashlib.sha256(payload).hexdigest()
    lock_file.write_bytes(f"{digest}  test.json\n".encode("utf-8"))

    ok, _ = verify_test_lock(test_file, lock_file)
    assert ok

    # 篡改单个字符立即失败
    test_file.write_bytes(payload + b" ")
    ok_tamper, msg_tamper = verify_test_lock(test_file, lock_file)
    assert not ok_tamper and "不匹配" in msg_tamper

    # CRLF 换行也拒绝
    test_file.write_bytes(payload.replace(b"\n", b"\r\n"))
    ok_crlf, msg_crlf = verify_test_lock(test_file, lock_file)
    assert not ok_crlf and "CRLF" in msg_crlf

    # 锁文件缺失拒绝
    lock_file.unlink()
    ok_missing, msg_missing = verify_test_lock(test_file, lock_file)
    assert not ok_missing and "不存在" in msg_missing


def test_match_evidence_cross_page_and_csv_source_doc() -> None:
    # 1. 跨页表格父块（P.36~P.37）命中 P.37 证据
    cross_chunk = RetrievedChunk(
        parent_id="p_cross",
        doc_id="inovance_2025_ar",
        company="汇川技术",
        fiscal_year=2025,
        page_no=36,
        page_end=37,
        content_type="table",
        content="| 指标 | 2025年 |\n| 研发占比 | 9.44% |",
        rrf_score=0.03,
    )
    ev_p37 = GoldEvidence(doc_id="inovance_2025_ar", page_no=37, section="研发投入", evidence_type="table", key_snippet="9.44%")
    ev_p38 = GoldEvidence(doc_id="inovance_2025_ar", page_no=38, section="研发投入", evidence_type="table", key_snippet="9.44%")
    assert match_evidence(cross_chunk, ev_p37)
    assert not match_evidence(cross_chunk, ev_p38)

    # 2. 同源财务 CSV：chunk.doc_id 为附表 ID，metadata.source_doc_id 为原始年报 ID，且数字格式千分位兼容
    csv_chunk = RetrievedChunk(
        parent_id="csv_p0",
        doc_id="mindray_fin_summary",
        company="迈瑞医疗",
        fiscal_year=2025,
        page_no=112,
        page_end=112,
        content_type="tabular_row",
        content="| 2025年 | 研发投入金额 | 3,928,860,837.00 | 元 |",
        rrf_score=0.03,
        metadata={"source_doc_id": "mindray_2025_ar"},
    )
    ev_csv = GoldEvidence(doc_id="mindray_fin_summary", page_no=112, section="财务摘要附表", evidence_type="tabular_row", key_snippet="3928860837.00")
    ev_ar = GoldEvidence(doc_id="mindray_2025_ar", page_no=112, section="研发投入", evidence_type="table", key_snippet="3,928,860,837.00")
    ev_other = GoldEvidence(doc_id="byd_2025_ar", page_no=112, section="研发投入", evidence_type="table", key_snippet="3,928,860,837.00")
    assert match_evidence(csv_chunk, ev_csv)
    assert match_evidence(csv_chunk, ev_ar)
    assert not match_evidence(csv_chunk, ev_other)


def test_llm_judge_evidence_first_retry_and_parse_error(test_settings: Settings) -> None:
    valid_json = json.dumps({
        "extracted_quotes": ["| 营业收入 | 1,000,000.00 |"],
        "faithfulness_reason": "数字与原文一致",
        "faithfulness": 1,
        "correctness_reason": "数值和单位准确",
        "correctness": 1,
    }, ensure_ascii=False)
    fenced_json = f"```json\n{valid_json}\n```"

    # 第一次返回非 JSON，第二次（自动重试）返回带围栏合法 JSON -> 成功并累加 Token
    client = SequenceChatClient(["无法判定，先输出非结构化文本", fenced_json], prompt_tokens=600, completion_tokens=100)
    judge = DeepSeekLLMJudge(client, test_settings)
    verdict = judge.judge("营收是多少？", "1,000,000.00元", "营业收入为1,000,000.00元", ["| 营业收入 | 1,000,000.00 |"])
    assert not verdict.parse_error
    assert verdict.faithfulness == 1 and verdict.correctness == 1
    assert verdict.extracted_quotes == ["| 营业收入 | 1,000,000.00 |"]
    assert verdict.prompt_tokens == 1200 and verdict.completion_tokens == 200
    assert verdict.estimated_cost_cny > 0

    # 两次均为非法 JSON（或 bool 伪装 int）-> parse_error=True，不崩溃
    bad_bool_json = json.dumps({"extracted_quotes": [], "faithfulness": True, "correctness": 1})
    bad_client = SequenceChatClient([bad_bool_json, "still broken"])
    bad_verdict = DeepSeekLLMJudge(bad_client, test_settings).judge("q", "g", "m", ["ctx"])
    assert bad_verdict.parse_error and len(bad_client.calls) == 2

    # 拒答短路：0 Token、0 调用
    ref_v = refused_verdict()
    assert ref_v.faithfulness == 0 and ref_v.correctness == 0 and ref_v.prompt_tokens == 0 and ref_v.skipped_reason == "refused"


def test_calibrate_judge_blind_export_and_kappa_report(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "details_config_d.jsonl"
    samples = []
    for idx in range(12):
        qtype = ("fact_text", "table_numeric", "cross_section")[idx % 3]
        jf = 1 if idx < 10 else 0
        jc = 1 if idx < 9 else 0
        samples.append({
            "id": f"dev_{idx+1:03d}",
            "config_mode": "config_d" if idx % 2 == 0 else "config_a",
            "question_type": qtype,
            "company": "比亚迪",
            "query": f"测试问题 {idx+1}",
            "gold_answer": f"标准答案 {idx+1}",
            "model_answer": f"模型回答 {idx+1}",
            "chunks": [{"doc_id": "byd_2025_ar", "page_no": 11 + idx, "content": f"证据正文 {idx+1}"}],
            "judge": {
                "extracted_quotes": [f"证据正文 {idx+1}"],
                "faithfulness": jf,
                "faithfulness_reason": "忠实" if jf else "无依据",
                "correctness": jc,
                "correctness_reason": "准确" if jc else "缺要点",
                "parse_error": False,
                "skipped_reason": "",
            },
        })
    # 混入 1 条不可答题，应自动排除在盲评外
    samples.append({"id": "dev_unans", "config_mode": "config_d", "question_type": "unanswerable", "company": "比亚迪", "query": "u", "gold_answer": "u", "model_answer": "u", "chunks": [], "judge": None})
    jsonl_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8")

    blind_csv = tmp_path / "calibration_blind.csv"
    key_json = tmp_path / "calibration_key.json"
    report_md = tmp_path / "judge_calibration.md"

    chosen = export_blind_set([jsonl_path], blind_csv=blind_csv, key_json=key_json, sample_size=10, seed=42)
    assert len(chosen) == 10

    with blind_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == BLIND_COLUMNS
        rows = list(reader)
    assert len(rows) == 10
    # 验证 blind CSV 未泄漏配置名或 Judge 字段
    raw_csv_text = blind_csv.read_text(encoding="utf-8-sig")
    assert "config_d" not in raw_csv_text and "config_a" not in raw_csv_text and "judge_" not in raw_csv_text

    # 未填写前评分应报错拦截
    with pytest.raises(ValueError, match="未完成或非法"):
        score_calibration(blind_csv, key_json, report_md)

    # 填入人工标注：故意制造 1 条 Faithfulness 与 1 条 Correctness 分歧 -> 一致率均为 9/10 = 90% >= 85%
    key_data = json.loads(key_json.read_text(encoding="utf-8"))
    for idx, row in enumerate(rows):
        meta = key_data["samples"][row["sample_id"]]
        hf = meta["judge_faithfulness"]
        hc = meta["judge_correctness"]
        if idx == 0:
            hf = 1 - hf
            row["human_note"] = "数字单位略模糊"
        if idx == 1:
            hc = 1 - hc
        row["human_faithfulness"] = str(hf)
        row["human_correctness"] = str(hc)

    with blind_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(BLIND_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    res = score_calibration(blind_csv, key_json, report_md, threshold=0.85)
    assert res["passed"]
    assert res["stats"]["faithfulness"]["agreement"] == 0.9
    assert res["stats"]["correctness"]["agreement"] == 0.9
    assert len(res["disagreements"]) == 2
    md_text = report_md.read_text(encoding="utf-8")
    assert "通过" in md_text and "数字单位略模糊" in md_text

    # 单一类别边界：p_e == 1 时 kappa 为 None（不除零报错）
    edge = compute_agreement_and_kappa([1, 1, 1], [1, 1, 1])
    assert edge["agreement"] == 1.0 and edge["kappa"] is None


def test_run_eval_budget_mode_denominators_and_caching(build_env: Callable[..., Any], tmp_path: Path) -> None:
    env = build_env("ok")
    cached_embedder = CachingEmbedder(env.embedder)
    env.pipeline.embedder = cached_embedder

    judge_ok = json.dumps({
        "extracted_quotes": ["| 营业收入 | 1,000,000.00 |"],
        "faithfulness_reason": "有原文依据",
        "faithfulness": 1,
        "correctness_reason": "准确",
        "correctness": 1,
    }, ensure_ascii=False)
    # 覆盖 A 组 2 题可回答 + D 组 2 题可回答 = 4 次 Judge 调用
    judge_client = SequenceChatClient([judge_ok] * 6)
    judge = DeepSeekLLMJudge(judge_client, env.settings)

    items = [
        EvalItem(
            id="s_001", split="dev", company="比亚迪", fiscal_year=2025, question_type="table_numeric",
            query="比亚迪2025年营业收入是多少？", gold_answer="1,000,000.00元",
            gold_evidences=[GoldEvidence(doc_id="byd_2025_ar", page_no=11, section="财务指标", evidence_type="table", key_snippet="1,000,000.00")],
        ),
        EvalItem(
            id="s_002", split="dev", company="比亚迪", fiscal_year=2025, question_type="cross_section",
            query="比亚迪研发投入和营业收入是多少？", gold_answer="研发投入60,000.00元，营业收入1,000,000.00元",
            gold_evidences=[
                GoldEvidence(doc_id="byd_2025_ar", page_no=32, section="研发", evidence_type="text", key_snippet="60,000.00"),
                GoldEvidence(doc_id="byd_2025_ar", page_no=11, section="财务", evidence_type="table", key_snippet="1,000,000.00"),
            ],
        ),
        EvalItem(
            id="s_003", split="dev", company="迈瑞医疗", fiscal_year=2025, question_type="unanswerable",
            query="迈瑞医疗2026年新能源汽车销量目标是多少？", gold_answer="未披露，无法回答。", gold_evidences=[],
        ),
    ]

    llm_calls_before_b = 0
    summaries: list[dict[str, Any]] = []
    recs_by_mode: dict[str, list[dict[str, Any]]] = {}
    modes: tuple[ConfigMode, ...] = ("config_a", "config_b", "config_c", "config_d")
    for mode in modes:
        before_qa = len(env.llm.calls)
        before_j = len(judge_client.calls)
        recs, summary = evaluate_config(
            items, env.pipeline, mode, budget_mode=True, filter_company=True, judge=judge, skip_judge=False, persist_trace=False
        )
        recs_by_mode[mode] = recs
        summaries.append(summary)
        if mode in ("config_b", "config_c"):
            # 省预算模式下 B/C 绝对不触发对话 LLM 与 Judge 调用
            assert len(env.llm.calls) == before_qa
            assert len(judge_client.calls) == before_j
        else:
            llm_calls_before_b += len(env.llm.calls) - before_qa

    # CachingEmbedder：3 条唯一 query 只应调用底层 embed 3 次（非 4*3=12 次）
    assert env.embedder.calls == 3 + 2  # build_env 建库阶段 2 次 + 本次 3 个唯一 query
    assert cached_embedder.cache_misses == 3 and cached_embedder.cache_hits == 9

    # persist_trace=False 时 query_traces 保持 0 行
    assert env.db.fetchall("SELECT COUNT(*) AS c FROM query_traces")[0]["c"] == 0

    by_mode = {s["config_mode"]: s for s in summaries}
    assert by_mode["config_a"]["metrics"]["page_hit_at_5"] == 1.0
    assert by_mode["config_d"]["metrics"]["faithfulness"] == 1.0
    # Config B 在省预算下 Refusal Acc 为 None 且 Markdown 渲染为 N/A (budget)（绝非 0.0%）
    assert by_mode["config_b"]["metrics"]["refusal_acc"] is None
    assert by_mode["config_b"]["metrics"]["faithfulness"] is None
    # Config C 走 Rerank 门控，有明确的 Refusal Acc 统计槽位（非 None）
    assert by_mode["config_c"]["metrics"]["refusal_acc"] is not None

    md = render_summary_markdown(
        split="dev", summaries=summaries, settings=env.settings, filter_company=True, budget_mode=True, seed=42
    )
    assert "| `config_b` |" in md and "N/A (budget)" in md

    # --no-company-filter 行为校验：迈瑞题闭滤开关时可检索到跨公司块
    recs_nofilt, _ = evaluate_config(
        items[:1], env.pipeline, "config_b", budget_mode=True, filter_company=False, judge=None, skip_judge=True, persist_trace=False
    )
    assert recs_nofilt[0]["page_hit"]

    # 低 Rerank 分场景下 Config C 通过门控成功拒答不可答题
    env_low = build_env("low")
    _, sum_low = evaluate_config(
        items, env_low.pipeline, "config_c", budget_mode=True, filter_company=True, judge=None, skip_judge=True, persist_trace=False
    )
    assert sum_low["metrics"]["refusal_acc"] == 1.0


def test_run_eval_test_split_enforces_lock(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    test_file = ds_dir / "test.json"
    lock_file = ds_dir / "TEST_SET_LOCK.sha256"
    raw_test = Path("eval/datasets/test.json").read_bytes()
    test_file.write_bytes(raw_test + b" ")  # 故意破坏哈希
    lock_file.write_bytes(Path("eval/datasets/TEST_SET_LOCK.sha256").read_bytes())

    rc = run_eval_main([
        "--split", "test",
        "--dry-run",
        "--dataset-dir", str(ds_dir),
        "--lock-file", str(lock_file),
    ])
    assert rc == 1


def test_run_eval_dry_run_dev_and_test() -> None:
    assert run_eval_main(["--split", "dev", "--dry-run"]) == 0
    assert run_eval_main(["--split", "test", "--dry-run"]) == 0


def test_run_eval_retrieval_only_zero_llm_calls(build_env: Callable[..., Any]) -> None:
    env = build_env("ok")
    judge_client = SequenceChatClient(["{}"])
    judge = DeepSeekLLMJudge(judge_client, env.settings)
    items = [
        EvalItem(
            id="r_001", split="dev", company="比亚迪", fiscal_year=2025, question_type="table_numeric",
            query="比亚迪2025年营业收入是多少？", gold_answer="1,000,000.00元",
            gold_evidences=[GoldEvidence(doc_id="byd_2025_ar", page_no=11, section="财务指标", evidence_type="table", key_snippet="1,000,000.00")],
        ),
        EvalItem(
            id="r_002", split="dev", company="迈瑞医疗", fiscal_year=2025, question_type="unanswerable",
            query="迈瑞医疗2026年新能源汽车销量目标是多少？", gold_answer="未披露，无法回答。", gold_evidences=[],
        ),
    ]
    sums = []
    for mode in ("config_a", "config_d"):
        _, s = evaluate_config(
            items, env.pipeline, mode, budget_mode=False, filter_company=True,
            judge=judge, skip_judge=False, persist_trace=False, retrieval_only=True,
        )
        sums.append(s)

    assert len(env.llm.calls) == 0 and len(judge_client.calls) == 0
    assert sums[0]["metrics"]["refusal_acc"] is None
    assert sums[1]["metrics"]["refusal_acc"] is not None
    md = render_summary_markdown(
        split="dev", summaries=sums, settings=env.settings, filter_company=True,
        budget_mode=False, seed=42, retrieval_only=True,
    )
    assert "N/A (retrieval)" in md
