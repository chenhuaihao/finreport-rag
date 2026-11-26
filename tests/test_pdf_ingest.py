"""第 1 周离线单元测试：使用 pymupdf 动态合成微型 PDF，零真实 PDF 依赖、零外部 API 调用。"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from app.ingest.chunker import FixedWindowChunker, ParentChildChunker
from app.ingest.pdf_parser import parse_pdf
from app.ingest.table_extractor import render_table_markdown
from app.schemas.document import ParsedBlock, ParsedPage, ParsedTable


def _draw_grid_table(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> None:
    """在合成测试 PDF 页面上绘制带清晰网格线的原生文本表格。"""
    y = y0
    for row in rows:
        x = x0
        for val, w in zip(row, col_widths):
            rect = pymupdf.Rect(x, y, x + w, y + row_height)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            if val:
                page.insert_text((x + 6, y + row_height - 7), val, fontsize=10, fontname="helv")
            x += w
        y += row_height


def test_header_footer_and_toc_filtering(tmp_path: Path) -> None:
    """验证高频页眉、底部页码自动剔除，且带点状引导符的目录页标记为 is_toc=True。"""
    pdf_path = tmp_path / "toc_test.pdf"
    doc = pymupdf.open()
    for pno in range(1, 5):
        page = doc.new_page(width=595, height=842)
        page.insert_text((200, 35), "ACME Corp 2025 Annual Report", fontsize=9, fontname="helv")
        page.insert_text((290, 795), str(pno), fontsize=9, fontname="helv")
        if pno == 2:
            page.insert_text((60, 90), "Table of Contents", fontsize=12, fontname="helv")
            for idx in range(6):
                page.insert_text((60, 120 + idx * 20), f"Section {idx + 1} ............ {idx + 3}", fontsize=10, fontname="helv")
        else:
            page.insert_text((60, 120), f"Body paragraph on page {pno} about revenue growth.", fontsize=11, fontname="helv")
    doc.save(pdf_path)
    doc.close()

    pages = parse_pdf(pdf_path, doc_id="acme_2025", company="ACME", fiscal_year=2025)
    assert len(pages) == 4
    assert pages[1].is_toc is True
    assert pages[2].is_toc is False
    for p in (pages[0], pages[2], pages[3]):
        full_txt = "\n".join(b.text for b in p.blocks)
        assert "ACME Corp 2025 Annual Report" not in full_txt
        assert p.removed_header_footer_lines >= 2


def test_grid_table_extraction_and_bbox_dedup(tmp_path: Path) -> None:
    """验证表格正确转 Markdown，且表格单元文字不会在普通正文块中重复抽取两次。"""
    pdf_path = tmp_path / "grid_dedup.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 100), "Key Financial Metrics (Unit: RMB)", fontsize=11, fontname="helv")
    _draw_grid_table(
        page,
        x0=50,
        y0=120,
        col_widths=[160, 140, 140],
        row_height=24,
        rows=[
            ["Metric", "2025", "2024"],
            ["Revenue", "803,964", "777,102"],
            ["NetProfit", "32,619", "40,254"],
        ],
    )
    page.insert_text((50, 260), "Conclusion paragraph after financial table.", fontsize=11, fontname="helv")
    doc.save(pdf_path)
    doc.close()

    pages = parse_pdf(pdf_path, doc_id="acme_2025", company="ACME", fiscal_year=2025)
    assert len(pages) == 1
    p = pages[0]
    assert len(p.tables) == 1
    tbl = p.tables[0]
    assert tbl.headers == ["Metric", "2025", "2024"]
    assert tbl.rows == [["Revenue", "803,964", "777,102"], ["NetProfit", "32,619", "40,254"]]
    assert "Key Financial Metrics" in tbl.title

    # 表格内部数据不得重复出现在普通正文块中
    plain_text = "\n".join(b.text for b in p.blocks if b.block_type == "text")
    assert "803,964" not in plain_text
    assert "32,619" not in plain_text
    assert "Conclusion paragraph after financial table." in plain_text


def test_cross_page_table_merge_and_non_consecutive_guard(tmp_path: Path) -> None:
    """验证连续页贴底/贴顶表格自动合并保留表头，非连续页码映射不会误合并。"""
    pdf_path = tmp_path / "cross_page.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 620), "Quarterly Summary", fontsize=11, fontname="helv")
    _draw_grid_table(
        p1, x0=50, y0=640, col_widths=[150, 120, 120], row_height=28,
        rows=[
            ["Item", "Q1", "Q2"],
            ["Revenue", "100", "120"],
            ["Operating", "30", "35"],
        ],
    )

    p2 = doc.new_page(width=595, height=842)
    _draw_grid_table(
        p2, x0=50, y0=75, col_widths=[150, 120, 120], row_height=28,
        rows=[
            ["Profit", "", ""],
            ["CashFlow", "40", "55"],
        ],
    )
    doc.save(pdf_path)
    doc.close()

    # 1) 连续页码 P.1 -> P.2：应合并且把跨页断行 "Operating" + "Profit" 粘合
    pages = parse_pdf(pdf_path, doc_id="acme_2025", company="ACME", fiscal_year=2025)
    all_tables = [t for p in pages for t in p.tables]
    assert len(all_tables) == 1
    merged = all_tables[0]
    assert merged.is_merged is True
    assert (merged.page_start, merged.page_end) == (1, 2)
    assert merged.headers == ["Item", "Q1", "Q2"]
    assert merged.rows[1] == ["Operating Profit", "30", "35"]
    assert merged.rows[2] == ["CashFlow", "40", "55"]

    # 2) 非连续原始页码映射（如 P.19 跳到 P.29）：绝不可误合并
    map_path = tmp_path / "pages.json"
    map_path.write_text(json.dumps({"original_pages_1based": [19, 29]}), encoding="utf-8")
    pages_gap = parse_pdf(pdf_path, doc_id="acme_2025", company="ACME", fiscal_year=2025, page_map_path=map_path)
    tables_gap = [t for p in pages_gap for t in p.tables]
    assert len(tables_gap) == 2
    assert all(not t.is_merged for t in tables_gap)


def test_parent_child_table_atomic_protection_vs_fixed_window() -> None:
    """验证 ParentChildChunker 绝不腰斩表格且子块必带表头，FixedWindowChunker 会机械切断表格。"""
    headers = ["指标项目", "2025年（元）", "2024年（元）", "同比增减"]
    rows = [[f"核心财务指标科目名称第{i:02d}项", f"{i * 1000000:,}.00", f"{i * 900000:,}.00", "+11.11%"] for i in range(1, 21)]
    md = render_table_markdown("主要会计数据 | 单位：元", headers, rows)
    tbl = ParsedTable(
        table_id="test_p11_t0", doc_id="test_2025", page_start=11, page_end=11,
        section="第二节 主要财务指标", title="主要会计数据 | 单位：元",
        headers=headers, rows=rows, markdown=md, bbox=(40, 100, 550, 700),
    )
    page = ParsedPage(
        doc_id="test_2025", company="测试公司", fiscal_year=2025, page_no=11,
        section="第二节 主要财务指标",
        blocks=[
            ParsedBlock(block_type="text", text="报告期内公司整体营收保持稳健增长。" * 15, page_no=11, page_end=11, section="第二节 主要财务指标"),
            ParsedBlock(block_type="table", text=md, page_no=11, page_end=11, section="第二节 主要财务指标", table=tbl),
        ],
        tables=[tbl],
    )

    _, fixed_children = FixedWindowChunker(chunk_size=500, chunk_overlap=80).chunk([page])
    pc_parents, pc_children = ParentChildChunker(child_table_max_chars=450, parent_table_max_chars=2400).chunk([page])

    # 基线滑窗必定切出无表头的残缺表格碎片
    fixed_orphan_tables = [
        c for c in fixed_children
        if sum(1 for ln in c.content.splitlines() if ln.strip().startswith("|")) >= 2 and "| ---" not in c.content
    ]
    assert len(fixed_orphan_tables) >= 1

    # 父子切分：每个表格子块必须携带表题、完整表头和分隔线，且所有数据行完整无截断
    parent_map = {p.parent_id: p for p in pc_parents}
    table_children = [c for c in pc_children if c.content_type == "table"]
    assert len(table_children) >= 2
    for c in table_children:
        assert c.parent_id in parent_map
        assert "| 指标项目 | 2025年（元） | 2024年（元） | 同比增减 |" in c.content
        assert "| --- | --- | --- | --- |" in c.content
        assert "主要会计数据 | 单位：元" in c.content
        # 每条 Markdown 数据行都必须以 | 开头且以 | 结尾，列数完整
        for ln in c.content.splitlines():
            if ln.strip().startswith("|"):
                assert ln.strip().endswith("|")
                assert ln.count("|") == len(headers) + 1

    # 校验 20 行数据在父块回溯中一行不丢
    table_parents = [p for p in pc_parents if p.content_type == "table"]
    joined_parents = "\n".join(p.content for p in table_parents)
    for i in range(1, 21):
        assert f"核心财务指标科目名称第{i:02d}项" in joined_parents
