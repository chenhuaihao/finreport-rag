"""30 条人工盲评校准脚本：分层导出盲评 CSV（隐藏配置与 Judge 分数）+ 计算一致率与 Cohen's Kappa。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.llm_judge import PROMPT_VERSION

DEFAULT_BLIND_CSV = Path("eval/calibration_blind.csv")
DEFAULT_KEY_JSON = Path("eval/calibration_key.json")
DEFAULT_REPORT_MD = Path("eval/judge_calibration.md")

BLIND_COLUMNS = (
    "sample_id",
    "question_type",
    "company",
    "query",
    "gold_answer",
    "retrieved_contexts",
    "model_answer",
    "human_faithfulness",
    "human_correctness",
    "human_note",
)


def _format_contexts(chunks: list[dict[str, Any]], max_chars_per_chunk: int = 1500) -> str:
    blocks: list[str] = []
    for ch in chunks:
        doc_id = ch.get("doc_id", "")
        page_no = ch.get("page_no", "")
        content = str(ch.get("content", ""))
        if len(content) > max_chars_per_chunk:
            content = content[:max_chars_per_chunk] + "...(截断)"
        blocks.append(f"[{doc_id} P.{page_no}]\n{content}")
    return "\n\n---\n\n".join(blocks)


def stratified_sample(records: list[dict[str, Any]], sample_size: int = 30, seed: int = 42) -> list[dict[str, Any]]:
    """按 (question_type, config_mode, judge_correctness) 分层确定性抽样，优先覆盖真实经过 Judge 判分的样本。"""
    eligible = [
        r for r in records
        if r.get("question_type") != "unanswerable"
        and isinstance(r.get("judge"), dict)
        and not r["judge"].get("parse_error")
    ]
    if not eligible:
        raise ValueError("未找到可用于校准的可回答 Judge 样本（请确认评测运行未开启 --skip-judge）")

    # 若真实调用 Judge 的样本已足够，优先排除直接拒答跳过的样本；不足时再补齐
    non_skipped = [r for r in eligible if not r["judge"].get("skipped_reason")]
    pool = non_skipped if len(non_skipped) >= sample_size else eligible

    rng = random.Random(seed)
    strata: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in pool:
        key = (
            str(rec.get("question_type", "")),
            str(rec.get("config_mode", "")),
            int(rec["judge"].get("correctness", 0)),
        )
        strata[key].append(rec)

    ordered_keys = sorted(strata.keys())
    for k in ordered_keys:
        rng.shuffle(strata[k])

    chosen: list[dict[str, Any]] = []
    target = min(sample_size, len(pool))
    while len(chosen) < target:
        progressed = False
        for k in ordered_keys:
            if strata[k]:
                chosen.append(strata[k].pop())
                progressed = True
                if len(chosen) >= target:
                    break
        if not progressed:
            break

    rng.shuffle(chosen)
    return chosen


def export_blind_set(
    detail_paths: list[Path],
    blind_csv: Path = DEFAULT_BLIND_CSV,
    key_json: Path = DEFAULT_KEY_JSON,
    sample_size: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """从评测 jsonl 明细分层抽样并导出盲评表（彻底隐藏 config_mode 与 judge 结论）。"""
    records: list[dict[str, Any]] = []
    for path in detail_paths:
        if not path.exists():
            raise FileNotFoundError(f"评测明细文件不存在：{path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    chosen = stratified_sample(records, sample_size=sample_size, seed=seed)
    blind_csv.parent.mkdir(parents=True, exist_ok=True)
    key_json.parent.mkdir(parents=True, exist_ok=True)

    samples_meta: dict[str, dict[str, Any]] = {}
    with blind_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(BLIND_COLUMNS))
        writer.writeheader()
        for idx, rec in enumerate(chosen, start=1):
            sid = f"cal_{idx:03d}"
            judge = rec["judge"]
            writer.writerow({
                "sample_id": sid,
                "question_type": rec.get("question_type", ""),
                "company": rec.get("company", ""),
                "query": rec.get("query", ""),
                "gold_answer": rec.get("gold_answer", ""),
                "retrieved_contexts": _format_contexts(rec.get("chunks") or []),
                "model_answer": rec.get("model_answer", ""),
                "human_faithfulness": "",
                "human_correctness": "",
                "human_note": "",
            })
            samples_meta[sid] = {
                "item_id": rec.get("id", ""),
                "config_mode": rec.get("config_mode", ""),
                "question_type": rec.get("question_type", ""),
                "company": rec.get("company", ""),
                "query": rec.get("query", ""),
                "gold_answer": rec.get("gold_answer", ""),
                "model_answer": rec.get("model_answer", ""),
                "judge_faithfulness": int(judge["faithfulness"]),
                "judge_correctness": int(judge["correctness"]),
                "judge_faithfulness_reason": str(judge.get("faithfulness_reason", "")),
                "judge_correctness_reason": str(judge.get("correctness_reason", "")),
                "extracted_quotes": list(judge.get("extracted_quotes") or []),
            }

    key_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "sample_size": len(chosen),
        "sources": [str(p) for p in detail_paths],
        "samples": samples_meta,
    }
    key_json.write_bytes((json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return chosen


def compute_agreement_and_kappa(human: list[int], judge: list[int]) -> dict[str, Any]:
    """计算一致率 p_o、Cohen's Kappa 与 2x2 混淆矩阵（显式处理单一类别导致 p_e=1 的边界）。"""
    if not human or len(human) != len(judge):
        raise ValueError("human 与 judge 序列必须非空且等长")
    for h, j in zip(human, judge):
        if h not in (0, 1) or j not in (0, 1):
            raise ValueError(f"标签必须为 0 或 1，收到 {(h, j)!r}")

    n = len(human)
    tp = sum(1 for h, j in zip(human, judge) if h == 1 and j == 1)
    tn = sum(1 for h, j in zip(human, judge) if h == 0 and j == 0)
    fp = sum(1 for h, j in zip(human, judge) if h == 0 and j == 1)
    fn = sum(1 for h, j in zip(human, judge) if h == 1 and j == 0)

    po = (tp + tn) / n
    pe = ((tp + fn) / n) * ((tp + fp) / n) + ((tn + fp) / n) * ((tn + fn) / n)
    kappa = None if abs(1.0 - pe) <= 1e-12 else round((po - pe) / (1.0 - pe), 4)
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "kappa": kappa,
    }


def _parse_binary_cell(raw: str | None) -> int | None:
    text = (raw or "").strip()
    if text in ("0", "1"):
        return int(text)
    return None


def _render_calibration_md(
    *,
    key_payload: dict[str, Any],
    stats: dict[str, dict[str, Any]],
    disagreements: list[dict[str, Any]],
    threshold: float,
    passed: bool,
) -> str:
    badge = "✅ 通过" if passed else "❌ 未通过"
    lines = [
        "# LLM-as-a-Judge 人工盲评校准报告",
        "",
        f"- **校准结论**：{badge}（门禁阈值：Faithfulness 与 Correctness 一致率均需 >= {threshold:.0%}）",
        f"- **评测样本数**：N = {stats['faithfulness']['n']}（随机种子 `{key_payload.get('seed')}`，Judge Prompt `{key_payload.get('prompt_version', PROMPT_VERSION)}`）",
        f"- **校准日期**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## 一、一致率与 Cohen's Kappa",
        "",
        "| 维度 | 样本数 | 人工一致率 ($p_o$) | 期望一致率 ($p_e$) | Cohen's $\\kappa$ | 混淆矩阵 (TP / TN / FP / FN) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    label_map = [("faithfulness", "Faithfulness"), ("correctness", "Correctness"), ("overall", "Overall (2N)")]
    for key, title in label_map:
        s = stats[key]
        k_str = f"{s['kappa']:.4f}" if s["kappa"] is not None else "N/A (单一类别)"
        cm = f"{s['tp']} / {s['tn']} / {s['fp']} / {s['fn']}"
        lines.append(f"| {title} | {s['n']} | {s['agreement']:.1%} | {s['expected_agreement']:.1%} | {k_str} | {cm} |")

    lines.extend(["", f"## 二、分歧样本明细（共 {len(disagreements)} 条）", ""])
    if not disagreements:
        lines.append("本次抽样无人工与 Judge 分歧样本。")
    else:
        lines.extend([
            "| 样本ID | 题型 | 配置 | 问题 | 忠实度 (人/Judge) | 正确率 (人/Judge) | Judge 理由 | 人工备注 |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
        ])
        for d in disagreements:
            q_short = d["query"].replace("|", "\\|").replace("\n", " ")[:40]
            reason = f"F:{d['judge_f_reason']} / C:{d['judge_c_reason']}".replace("|", "\\|").replace("\n", " ")
            note = (d["human_note"] or "—").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {d['sample_id']} | {d['question_type']} | {d['config_mode']} | {q_short} | "
                f"{d['hf']} / {d['jf']} | {d['hc']} / {d['jc']} | {reason} | {note} |"
            )
    return "\n".join(lines) + "\n"


def score_calibration(
    blind_csv: Path = DEFAULT_BLIND_CSV,
    key_json: Path = DEFAULT_KEY_JSON,
    report_md: Path = DEFAULT_REPORT_MD,
    threshold: float = 0.85,
) -> dict[str, Any]:
    """读回人工盲评表与对照密钥，校验完整性并生成 judge_calibration.md。"""
    if not blind_csv.exists():
        raise FileNotFoundError(f"盲评 CSV 不存在：{blind_csv}")
    if not key_json.exists():
        raise FileNotFoundError(f"对照密钥不存在：{key_json}")

    key_payload = json.loads(key_json.read_text(encoding="utf-8"))
    samples: dict[str, dict[str, Any]] = key_payload.get("samples") or {}
    if not samples:
        raise ValueError(f"{key_json} 中无样本记录")

    with blind_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    bad_rows: list[str] = []
    seen: set[str] = set()
    hf_list, jf_list, hc_list, jc_list = [], [], [], []
    disagreements: list[dict[str, Any]] = []

    for row in rows:
        sid = (row.get("sample_id") or "").strip()
        if sid not in samples:
            bad_rows.append(f"{sid or '<空ID>'}(不在密钥中)")
            continue
        seen.add(sid)
        hf = _parse_binary_cell(row.get("human_faithfulness"))
        hc = _parse_binary_cell(row.get("human_correctness"))
        if hf is None or hc is None:
            bad_rows.append(f"{sid}(需填 0 或 1)")
            continue

        meta = samples[sid]
        jf, jc = int(meta["judge_faithfulness"]), int(meta["judge_correctness"])
        hf_list.append(hf)
        jf_list.append(jf)
        hc_list.append(hc)
        jc_list.append(jc)
        if hf != jf or hc != jc:
            disagreements.append({
                "sample_id": sid,
                "question_type": meta["question_type"],
                "config_mode": meta["config_mode"],
                "query": meta["query"],
                "hf": hf,
                "jf": jf,
                "hc": hc,
                "jc": jc,
                "judge_f_reason": meta.get("judge_faithfulness_reason", ""),
                "judge_c_reason": meta.get("judge_correctness_reason", ""),
                "human_note": (row.get("human_note") or "").strip(),
            })

    missing = sorted(set(samples.keys()) - seen)
    if missing:
        bad_rows.append(f"缺失样本 {missing[:5]}")
    if bad_rows:
        raise ValueError(f"盲评表存在未完成或非法标注行：{', '.join(bad_rows)}")

    stats = {
        "faithfulness": compute_agreement_and_kappa(hf_list, jf_list),
        "correctness": compute_agreement_and_kappa(hc_list, jc_list),
        "overall": compute_agreement_and_kappa([*hf_list, *hc_list], [*jf_list, *jc_list]),
    }
    passed = stats["faithfulness"]["agreement"] >= threshold and stats["correctness"]["agreement"] >= threshold

    md = _render_calibration_md(
        key_payload=key_payload, stats=stats, disagreements=disagreements, threshold=threshold, passed=passed
    )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_bytes(md.encode("utf-8"))
    return {"passed": passed, "stats": stats, "disagreements": disagreements, "report_md": str(report_md)}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM Judge 30 条人工盲评校准工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="从评测 jsonl 抽取 30 条盲评样本导出 CSV")
    p_exp.add_argument("--inputs", nargs="+", type=Path, required=True, help="一个或多个 details_<config>.jsonl")
    p_exp.add_argument("--blind-csv", type=Path, default=DEFAULT_BLIND_CSV)
    p_exp.add_argument("--key-json", type=Path, default=DEFAULT_KEY_JSON)
    p_exp.add_argument("--sample-size", type=int, default=30)
    p_exp.add_argument("--seed", type=int, default=42)

    p_scr = sub.add_parser("score", help="读回盲评 CSV，计算一致率与 Cohen's Kappa 并输出校准报告")
    p_scr.add_argument("--blind-csv", type=Path, default=DEFAULT_BLIND_CSV)
    p_scr.add_argument("--key-json", type=Path, default=DEFAULT_KEY_JSON)
    p_scr.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    p_scr.add_argument("--threshold", type=float, default=0.85)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "export":
        chosen = export_blind_set(
            args.inputs, blind_csv=args.blind_csv, key_json=args.key_json, sample_size=args.sample_size, seed=args.seed
        )
        print(f"✅ 已导出 {len(chosen)} 条盲评样本至 {args.blind_csv}（密钥存于 {args.key_json}）")
        return 0

    res = score_calibration(
        blind_csv=args.blind_csv, key_json=args.key_json, report_md=args.report_md, threshold=args.threshold
    )
    f_s, c_s = res["stats"]["faithfulness"], res["stats"]["correctness"]
    status = "✅ 通过" if res["passed"] else "❌ 未通过"
    print(
        f"{status} | Faithfulness={f_s['agreement']:.1%} (κ={f_s['kappa']}) | "
        f"Correctness={c_s['agreement']:.1%} (κ={c_s['kappa']}) | 报告={args.report_md}"
    )
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
