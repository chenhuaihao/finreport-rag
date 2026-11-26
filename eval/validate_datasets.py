"""60 题 Dev/Test 标注集自动校验脚本（全程 0 API、仅对照原始 PDF 与 CSV 核验，严禁读取切分块）。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

DEFAULT_TEST_PATH = Path("eval/datasets/test.json")
DEFAULT_LOCK_PATH = Path("eval/datasets/TEST_SET_LOCK.sha256")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_TYPES = ("fact_text", "table_numeric", "cross_section", "unanswerable")
EXPECTED_QUOTAS = {
    "dev": {
        "total": 20,
        "types": {"fact_text": 6, "table_numeric": 7, "cross_section": 4, "unanswerable": 3},
        "company_counts_sorted": [6, 7, 7],
    },
    "test": {
        "total": 40,
        "types": {"fact_text": 12, "table_numeric": 14, "cross_section": 8, "unanswerable": 6},
        "company_counts_sorted": [13, 13, 14],
    },
}


COMPANY_DOC_MAP = {
    "比亚迪": "byd_2025_ar",
    "迈瑞医疗": "mindray_2025_ar",
    "汇川技术": "inovance_2025_ar",
}

# 不可答题全本负向探针：确保原始 PDF 中确无对应披露，避免误标为 unanswerable
UNANSWERABLE_PROBES: dict[str, dict[str, Any]] = {
    "dev_018": {
        "doc_id": "byd_2025_ar",
        "confirm_page": 39,
        "confirm_contains": ["研发投入金额（元）", "63,441,379,000.00"],
        "confirm_absent_on_page": ["2023年"],
        "forbidden_regex": r"2023年研发投入.{0,15}\d",
    },
    "dev_019": {
        "doc_id": "mindray_2025_ar",
        "confirm_page": 100,
        "confirm_contains": ["客户一", "客户五"],
        "confirm_absent_on_page": [],
        "forbidden_regex": r"客户一[：:].{2,20}(公司|集团|医院)",
    },
    "dev_020": {
        "doc_id": "inovance_2025_ar",
        "confirm_page": 48,
        "confirm_contains": ["2026年"],
        "confirm_absent_on_page": [],
        "forbidden_regex": r"2026年.{0,15}(营业收入|营收).{0,10}(目标|预算|预计达到|力争实现).{0,10}\d",
    },
    "test_035": {
        "doc_id": "byd_2025_ar",
        "confirm_page": 14,
        "confirm_contains": ["4,602,436"],
        "confirm_absent_on_page": ["仰望"],
        "forbidden_regex": r"仰望(品牌)?(全年|年度)?(整车)?(销量|毛利率).{0,8}\d",
    },
    "test_036": {
        "doc_id": "byd_2025_ar",
        "confirm_page": 31,
        "confirm_contains": ["客户一", "供应商一"],
        "confirm_absent_on_page": [],
        "forbidden_regex": r"(客户一|供应商一)[：:].{2,20}(公司|集团)",
    },
    "test_037": {
        "doc_id": "mindray_2025_ar",
        "confirm_page": 25,
        "confirm_contains": ["2026年全年公司国内业务有望实现正增长"],
        "confirm_absent_on_page": [],
        "forbidden_regex": r"2026年.{0,15}(营业收入|净利润).{0,10}(目标|指引|预计达到).{0,10}\d",
    },
    "test_038": {
        "doc_id": "mindray_2025_ar",
        "confirm_page": 96,
        "confirm_contains": ["分地区", "境内", "境外"],
        "confirm_absent_on_page": ["广东省", "北京市"],
        "forbidden_regex": r"(广东省|北京市).{0,12}营业收入.{0,10}\d",
    },
    "test_039": {
        "doc_id": "inovance_2025_ar",
        "confirm_page": 30,
        "confirm_contains": ["人形机器人调整至“新兴产业”"],
        "confirm_absent_on_page": [],
        "forbidden_regex": r"人形机器人.{0,12}(营业收入|毛利率).{0,10}\d",
    },
    "test_040": {
        "doc_id": "inovance_2025_ar",
        "confirm_page": 29,
        "confirm_contains": ["分地区", "中国内地", "境外"],
        "confirm_absent_on_page": ["欧洲", "北美", "东南亚"],
        "forbidden_regex": r"(欧洲|北美|东南亚).{0,12}营业收入.{0,10}\d",
    },
}


class GoldEvidence(BaseModel):
    doc_id: str = Field(..., min_length=1)
    page_no: int = Field(..., ge=1)
    section: str = Field(..., min_length=1)
    evidence_type: str = Field(..., pattern="^(text|table|tabular_row)$")
    key_snippet: str = Field(..., min_length=1)


class EvalItem(BaseModel):
    id: str = Field(..., min_length=1)
    split: str = Field(..., pattern="^(dev|test)$")
    company: str = Field(..., pattern="^(比亚迪|迈瑞医疗|汇川技术)$")
    fiscal_year: int = 2025
    question_type: str = Field(..., pattern="^(fact_text|table_numeric|cross_section|unanswerable)$")
    query: str = Field(..., min_length=5)
    gold_answer: str = Field(..., min_length=5)
    gold_evidences: list[GoldEvidence]


def _norm(text: str) -> str:
    """去除 PDF 排版折行/字距空格后再做子串精确匹配。"""
    return re.sub(r"\s+", "", text)


def compute_file_sha256(path: Path) -> str:
    """计算文件原始字节的 SHA-256（小写十六进制）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_test_lock(
    test_path: Path = DEFAULT_TEST_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
) -> tuple[bool, str]:
    """校验 test.json 是否为 UTF-8 LF 且 SHA-256 与 TEST_SET_LOCK.sha256 一致。"""
    if not lock_path.exists():
        return False, f"锁定文件不存在：{lock_path}"
    if not test_path.exists():
        return False, f"测试集文件不存在：{test_path}"

    lines = [ln.strip() for ln in lock_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return False, f"锁定文件为空：{lock_path}"

    expected = lines[0].split()[0].lower()
    if not _SHA256_HEX_RE.match(expected):
        return False, f"锁定文件格式非法（首字段非 64 位十六进制 SHA-256）：{lines[0]!r}"

    raw = test_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return False, f"{test_path} 包含 UTF-8 BOM，请转为无 BOM 的 UTF-8（LF）"
    if b"\r" in raw:
        return False, f"{test_path} 包含 CR/CRLF 换行符，请统一为 LF 换行"

    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        return False, f"SHA-256 不匹配（测试集疑似被修改）！期望={expected}，实际={actual}"
    return True, f"SHA-256 校验通过：{actual} ({test_path.name})"


class SourceVerifier:
    """直接读取 data/raw/*.pdf 与 data/tables/*.csv 验证原文页码与 key_snippet。"""

    def __init__(self, raw_dir: Path = Path("data/raw"), tables_dir: Path = Path("data/tables")) -> None:
        self._raw_dir = raw_dir
        self._tables_dir = tables_dir
        self._pdf_cache: dict[str, pymupdf.Document] = {}
        self._csv_cache: dict[str, list[dict[str, str]]] = {}

    def close(self) -> None:
        for doc in self._pdf_cache.values():
            doc.close()

    def _get_pdf(self, doc_id: str) -> pymupdf.Document:
        doc = self._pdf_cache.get(doc_id)
        if doc is None:
            doc = pymupdf.open(self._raw_dir / f"{doc_id}.pdf")
            self._pdf_cache[doc_id] = doc
        return doc

    def verify_evidence(self, ev: GoldEvidence) -> tuple[bool, str]:
        pdf_path = self._raw_dir / f"{ev.doc_id}.pdf"
        csv_path = self._tables_dir / f"{ev.doc_id}.csv"
        needle = _norm(ev.key_snippet)

        if ev.evidence_type == "tabular_row":
            if not csv_path.exists():
                return False, f"CSV 不存在：{csv_path}"
            rows = self._csv_cache.get(ev.doc_id)
            if rows is None:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self._csv_cache[ev.doc_id] = rows
            matched = [
                r for r in rows
                if int(r["source_page"]) == ev.page_no and needle in _norm("".join(r.values()))
            ]
            return (True, "ok") if matched else (False, f"CSV {ev.doc_id} P.{ev.page_no} 未命中 {ev.key_snippet!r}")

        if not pdf_path.exists():
            return False, f"PDF 不存在：{pdf_path}"
        doc = self._get_pdf(ev.doc_id)
        if ev.page_no > len(doc):
            return False, f"页码越界：{ev.doc_id} P.{ev.page_no} > {len(doc)}"
        page_text = _norm(doc[ev.page_no - 1].get_text("text"))
        if needle in page_text:
            return True, "ok"
        return False, f"PDF {ev.doc_id} P.{ev.page_no} 未命中 {ev.key_snippet!r}"

    def verify_unanswerable(self, item_id: str) -> tuple[bool, str]:
        probe = UNANSWERABLE_PROBES.get(item_id)
        if not probe:
            return False, f"缺少 {item_id} 的负向原文探针定义"
        doc = self._get_pdf(probe["doc_id"])
        page_text = _norm(doc[probe["confirm_page"] - 1].get_text("text"))
        for kw in probe["confirm_contains"]:
            if _norm(kw) not in page_text:
                return False, f"{item_id} 对照页 {probe['doc_id']} P.{probe['confirm_page']} 缺少锚点 {kw!r}"
        for kw in probe["confirm_absent_on_page"]:
            if _norm(kw) in page_text:
                return False, f"{item_id} 对照页 {probe['doc_id']} P.{probe['confirm_page']} 意外出现 {kw!r}"
        pat = re.compile(probe["forbidden_regex"])
        for pno, page in enumerate(doc, 1):
            m = pat.search(_norm(page.get_text("text")))
            if m:
                return False, f"{item_id} 全本负向探针在 {probe['doc_id']} P.{pno} 命中可疑披露: {m.group(0)!r}"
        return True, "ok"


def validate_split(path: Path, split: str, verifier: SourceVerifier) -> tuple[list[EvalItem], list[str]]:
    errors: list[str] = []
    raw_list: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    items = [EvalItem.model_validate(obj) for obj in raw_list]
    quota = EXPECTED_QUOTAS[split]

    if len(items) != quota["total"]:
        errors.append(f"[{split}] 总题数不符：{len(items)} != {quota['total']}")
    ids = [it.id for it in items]
    if len(ids) != len(set(ids)):
        errors.append(f"[{split}] 存在重复题号")

    type_cnt = Counter(it.question_type for it in items)
    if dict(type_cnt) != quota["types"]:
        errors.append(f"[{split}] 题型配比不符：{dict(type_cnt)} != {quota['types']}")

    comp_cnt = Counter(it.company for it in items)
    if sorted(comp_cnt.values()) != quota["company_counts_sorted"]:
        errors.append(f"[{split}] 公司分布不符：{dict(comp_cnt)}")

    pdf_table_only = 0
    total_table_numeric = 0

    for it in items:
        if it.split != split:
            errors.append(f"{it.id}: split 字段错误 {it.split!r}")
        if it.question_type == "unanswerable":
            if it.gold_evidences:
                errors.append(f"{it.id}: unanswerable 的 gold_evidences 必须为空列表")
            ok, msg = verifier.verify_unanswerable(it.id)
            if not ok:
                errors.append(f"{it.id}: {msg}")
            continue

        if not it.gold_evidences:
            errors.append(f"{it.id}: 可回答题缺少 gold_evidences")
            continue

        if it.question_type == "cross_section":
            distinct_pages = {(e.doc_id, e.page_no) for e in it.gold_evidences}
            if len(distinct_pages) < 2:
                errors.append(f"{it.id}: cross_section 必须至少关联 2 个不同页码/章节，当前仅 {distinct_pages}")

        if it.question_type == "table_numeric":
            total_table_numeric += 1
            if all(e.evidence_type == "table" for e in it.gold_evidences):
                pdf_table_only += 1

        for ev in it.gold_evidences:
            ok, msg = verifier.verify_evidence(ev)
            if not ok:
                errors.append(f"{it.id}: {msg}")

    ratio = pdf_table_only / max(total_table_numeric, 1)
    if ratio < 2 / 3:
        errors.append(f"[{split}] table_numeric 纯 PDF 复杂表占比 {pdf_table_only}/{total_table_numeric} ({ratio:.1%}) < 66.7%")

    return items, errors


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="60 题 Dev/Test 标注集与 TEST_SET_LOCK.sha256 校验脚本")
    parser.add_argument(
        "--check-lock",
        action="store_true",
        help="仅快速校验 test.json 与 TEST_SET_LOCK.sha256 的哈希一致性（评测运行前门禁）",
    )
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_PATH, help="待校验的 test.json 路径")
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_PATH, help="SHA-256 锁定文件路径")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.check_lock:
        ok, msg = verify_test_lock(args.test_file, args.lock_file)
        print(f"✅ {msg}" if ok else f"❌ {msg}")
        return 0 if ok else 1

    verifier = SourceVerifier()
    try:
        all_items: list[EvalItem] = []
        all_errors: list[str] = []
        for split in ("dev", "test"):
            path = Path("eval/datasets") / f"{split}.json"
            items, errs = validate_split(path, split, verifier)
            all_items.extend(items)
            all_errors.extend(errs)
            t_cnt = Counter(i.question_type for i in items)
            c_cnt = Counter(i.company for i in items)
            tbl_pdf = sum(1 for i in items if i.question_type == "table_numeric" and all(e.evidence_type == "table" for e in i.gold_evidences))
            tbl_tot = t_cnt["table_numeric"]
            print(f"[{split.upper()}] 共 {len(items)} 题 | 题型={dict(t_cnt)} | 公司={dict(c_cnt)} | 纯PDF复杂表={tbl_pdf}/{tbl_tot} ({tbl_pdf/tbl_tot:.1%})")

        # 检查 Dev / Test 之间无重复 query 与无重复 (doc_id, page_no, key_snippet)
        queries = [_norm(i.query) for i in all_items]
        if len(queries) != len(set(queries)):
            all_errors.append("Dev 与 Test 之间存在重复 query")
        dev_ev = {(e.doc_id, e.page_no, _norm(e.key_snippet)) for i in all_items if i.split == "dev" for e in i.gold_evidences}
        test_ev = {(e.doc_id, e.page_no, _norm(e.key_snippet)) for i in all_items if i.split == "test" for e in i.gold_evidences}
        overlap = dev_ev & test_ev
        if overlap:
            all_errors.append(f"Dev 与 Test 存在完全重复的证据锚点: {overlap}")

        lock_msg = ""
        if args.lock_file.exists():
            lock_ok, lock_msg = verify_test_lock(args.test_file, args.lock_file)
            if not lock_ok:
                all_errors.append(lock_msg)

        if all_errors:
            print("\n❌ 校验失败：")
            for e in all_errors:
                print(f"  - {e}")
            return 1
        unans_cnt = sum(1 for i in all_items if i.question_type == "unanswerable")
        print(
            f"\n✅ 全部 {len(all_items)} 题校验通过（Schema、配比、公司均衡、PDF/CSV 原文页码与 key_snippet 100% 精确命中、"
            f"{unans_cnt}/{unans_cnt} 不可答题全本负向探针通过、Dev/Test 证据零重叠）！"
        )
        if lock_msg:
            print(f"✅ {lock_msg}")
        return 0
    finally:
        verifier.close()


if __name__ == "__main__":
    raise SystemExit(main())
