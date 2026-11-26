"""结构化财务摘要附表（CSV / XLSX）解析器：生成带列头与溯源页码的语义化父/子块。"""

from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import openpyxl

from app.core.config import ChunkStrategy
from app.schemas.document import ChildChunk, ParentChunk

REQUIRED_COLUMNS = (
    "company", "stock_code", "fiscal_year", "metric_name",
    "value", "unit", "yoy_pct", "source_doc_id", "source_page",
)
_YEAR_RE = re.compile(r"(20\d{2})")


def _read_rows(file_path: Path) -> list[dict[str, str]]:
    """读取 .csv 或 .xlsx 为标准字典列表，自动处理 UTF-8 BOM 与单元格空白。"""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers = [h.strip() for h in (reader.fieldnames or [])]
            _validate_headers(headers, file_path)
            return [
                {k.strip(): ("" if v is None else str(v).strip()) for k, v in row.items() if k}
                for row in reader
                if any((v or "").strip() for v in row.values())
            ]
    if suffix in (".xlsx", ".xlsm"):
        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        try:
            ws = wb.active
            it = ws.iter_rows(values_only=True)
            header_row = next(it, None)
            if not header_row:
                raise ValueError(f"Excel 文件为空：{file_path}")
            headers = ["" if c is None else str(c).strip() for c in header_row]
            _validate_headers(headers, file_path)
            rows: list[dict[str, str]] = []
            for values in it:
                if not any(v is not None and str(v).strip() for v in values):
                    continue
                rows.append({
                    h: ("" if i >= len(values) or values[i] is None else str(values[i]).strip())
                    for i, h in enumerate(headers) if h
                })
            return rows
        finally:
            wb.close()
    raise ValueError(f"不支持的附表格式（仅支持 .csv / .xlsx）：{file_path}")


def _validate_headers(headers: list[str], file_path: Path) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in headers]
    if missing:
        raise ValueError(f"{file_path.name} 缺少必备列：{missing}")


def _format_value(raw_val: str, unit: str) -> str:
    """将纯数字格式化为千分位可读文本（保留原小数位），提升检索与阅读清晰度。"""
    num = float(raw_val.replace(",", ""))
    if unit == "%" or abs(num) < 1000:
        return raw_val.replace(",", "")
    decimals = len(raw_val.split(".")[1]) if "." in raw_val else 0
    return f"{num:,.{decimals}f}"


def _infer_report_year(rows: list[dict[str, str]]) -> int:
    """推断所属年报报告期（如 byd_2025_ar -> 2025），使 fiscal_year 过滤与年报 PDF 对齐。"""
    for r in rows:
        m = _YEAR_RE.search(r["source_doc_id"])
        if m:
            return int(m.group(1))
    return max(int(r["fiscal_year"]) for r in rows)


def _render_metric_card(
    company: str,
    stock_code: str,
    metric_name: str,
    source_doc_id: str,
    source_page: int,
    rows: list[dict[str, str]],
) -> str:
    """按指标聚合近 3 年完整对比 Markdown 卡片作为父块，回答跨年度趋势时一次给齐。"""
    lines = [
        f"[{company}（{stock_code}）财务摘要附表 | {metric_name} | 摘自 {source_doc_id} P.{source_page}]",
        "| 年度 | 指标名称 | 数值 | 单位 | 同比变动 | 溯源页码 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(rows, key=lambda x: int(x["fiscal_year"]), reverse=True):
        val_str = _format_value(r["value"], r["unit"])
        yoy = r["yoy_pct"] or "—"
        lines.append(f"| {r['fiscal_year']}年 | {metric_name} | {val_str} | {r['unit']} | {yoy} | P.{r['source_page']} |")
    return "\n".join(lines)


def _render_row_sentence(r: dict[str, str]) -> str:
    """单年度自然语言语义句作为子块：保留完整公司名、年度、千分位数值、单位与页码。"""
    val_str = _format_value(r["value"], r["unit"])
    yoy_part = f"，同比变动 {r['yoy_pct']}" if r["yoy_pct"] else ""
    return (
        f"{r['company']}（{r['stock_code']}）{r['fiscal_year']}年 {r['metric_name']}："
        f"{val_str} {r['unit']}{yoy_part}（来源：{r['source_doc_id']} P.{r['source_page']}）。"
    )


def parse_tabular(
    file_path: str | Path,
    strategy: ChunkStrategy = "parent_child",
    doc_id: str | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """解析财务摘要 CSV/XLSX 为父/子块。

    doc_id 默认取独立附表名（如 byd_fin_summary），避免局部重建时误删对应年报 PDF 数据；
    原始年报 ID 保留在 metadata['source_doc_id'] 供评测与溯源对齐。
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"财务附表文件不存在：{path}")
    rows = _read_rows(path)
    if not rows:
        return [], []

    # 校验每一行关键字段与数值合法性
    for idx, r in enumerate(rows, start=2):
        for col in ("company", "stock_code", "fiscal_year", "metric_name", "value", "unit", "source_doc_id", "source_page"):
            if not r[col]:
                raise ValueError(f"{path.name} 第 {idx} 行缺少字段 {col}")
        int(r["fiscal_year"])
        int(r["source_page"])
        float(r["value"].replace(",", ""))

    table_doc_id = doc_id or path.stem
    report_year = _infer_report_year(rows)

    grouped: OrderedDict[tuple[str, str], list[dict[str, str]]] = OrderedDict()
    for r in rows:
        grouped.setdefault((r["company"], r["metric_name"]), []).append(r)

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    prefix = "fixed" if strategy == "fixed" else "pc_p"

    for idx, ((company, metric_name), grp) in enumerate(grouped.items()):
        pages = sorted({int(r["source_page"]) for r in grp})
        source_doc_id = grp[0]["source_doc_id"]
        stock_code = grp[0]["stock_code"]
        years = sorted({int(r["fiscal_year"]) for r in grp})
        pid = f"{table_doc_id}_{prefix}_{idx:04d}"
        card = _render_metric_card(company, stock_code, metric_name, source_doc_id, pages[0], grp)

        parents.append(
            ParentChunk(
                parent_id=pid,
                doc_id=table_doc_id,
                company=company,
                fiscal_year=report_year,
                doc_type="financial_csv",
                page_no=pages[0],
                page_end=pages[-1],
                section="财务摘要附表",
                content_type="tabular_row",
                table_title=f"{company} {metric_name}（{min(years)}-{max(years)}）",
                content=card,
                char_count=len(card),
                metadata={
                    "strategy": strategy,
                    "source_doc_id": source_doc_id,
                    "stock_code": stock_code,
                    "metric_name": metric_name,
                    "years": years,
                },
            )
        )

        if strategy == "fixed":
            children.append(
                ChildChunk(
                    chunk_id=pid,
                    parent_id=pid,
                    strategy="fixed",
                    doc_id=table_doc_id,
                    company=company,
                    fiscal_year=report_year,
                    doc_type="financial_csv",
                    page_no=pages[0],
                    page_end=pages[-1],
                    section="财务摘要附表",
                    content_type="tabular_row",
                    content=card,
                    char_count=len(card),
                )
            )
        else:
            for c_sub, r in enumerate(sorted(grp, key=lambda x: int(x["fiscal_year"]), reverse=True)):
                sent = _render_row_sentence(r)
                pno = int(r["source_page"])
                children.append(
                    ChildChunk(
                        chunk_id=f"{pid}_c{c_sub:03d}",
                        parent_id=pid,
                        strategy="parent_child",
                        doc_id=table_doc_id,
                        company=company,
                        fiscal_year=report_year,
                        doc_type="financial_csv",
                        page_no=pno,
                        page_end=pno,
                        section="财务摘要附表",
                        content_type="tabular_row",
                        content=sent,
                        char_count=len(sent),
                    )
                )
    return parents, children
