"""财务摘要附表解析、增量指纹建库及迈瑞/汇川边界回归全离线单元测试（0 外部请求）。"""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pymupdf
import pytest

from app.core.config import Settings
from app.db.database import Database
from app.ingest.build_index import DocumentSpec, build_indexes
from app.ingest.pdf_parser import parse_pdf
from app.ingest.tabular_parser import parse_tabular
from app.retrieval.vector_store import ChromaVectorStore
from tests.conftest import HashingEmbedder

_SAMPLE_CSV = """company,stock_code,fiscal_year,metric_name,value,unit,yoy_pct,source_doc_id,source_page
比亚迪,002594.SZ,2025,营业收入,803964958000.00,元,3.46%,byd_2025_ar,11
比亚迪,002594.SZ,2024,营业收入,777102455000.00,元,,byd_2025_ar,11
比亚迪,002594.SZ,2025,研发投入占营业收入比例,7.89,%,0.92%,byd_2025_ar,39
"""


def _write_mini_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 120), "BYD 2025 Annual Report summary paragraph for indexing tests.", fontsize=11, fontname="helv")
    doc.save(path)
    doc.close()


def test_tabular_csv_and_xlsx_parsing(tmp_path: Path) -> None:
    """验证 CSV 与 XLSX 解析：独立 doc_id、保留 source_doc_id、报告期对齐与双策略切分。"""
    csv_path = tmp_path / "byd_fin_summary.csv"
    csv_path.write_text(_SAMPLE_CSV, encoding="utf-8-sig")

    parents_pc, children_pc = parse_tabular(csv_path, strategy="parent_child")
    assert len(parents_pc) == 2 and len(children_pc) == 3
    rev_parent = parents_pc[0]
    assert rev_parent.doc_id == "byd_fin_summary"
    assert rev_parent.doc_type == "financial_csv"
    assert rev_parent.fiscal_year == 2025
    assert rev_parent.page_no == 11
    assert rev_parent.metadata["source_doc_id"] == "byd_2025_ar"
    assert "803,964,958,000.00" in rev_parent.content and "777,102,455,000.00" in rev_parent.content
    assert all(c.doc_id == "byd_fin_summary" and c.fiscal_year == 2025 for c in children_pc)
    assert any("2024年 营业收入：777,102,455,000.00 元" in c.content for c in children_pc)

    parents_fx, children_fx = parse_tabular(csv_path, strategy="fixed")
    assert len(parents_fx) == 2 and len(children_fx) == 2
    assert all(c.chunk_id == c.parent_id and c.strategy == "fixed" for c in children_fx)

    # 同步验证 .xlsx 读取一致性
    xlsx_path = tmp_path / "byd_fin_summary.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    for line in _SAMPLE_CSV.strip().splitlines():
        ws.append(line.split(","))
    wb.save(xlsx_path)
    wb.close()
    p_xlsx, c_xlsx = parse_tabular(xlsx_path, strategy="parent_child")
    assert len(p_xlsx) == len(parents_pc) and len(c_xlsx) == len(children_pc)


def test_build_index_fingerprint_skip_and_strategy_isolation(tmp_path: Path) -> None:
    """验证 SHA-256 防重跑、修改 CSV 不误删 PDF，以及按 (doc_id, strategy) 独立更新。"""
    pdf_path = tmp_path / "byd_2025_ar.pdf"
    csv_path = tmp_path / "byd_fin_summary.csv"
    _write_mini_pdf(pdf_path)
    csv_path.write_text(_SAMPLE_CSV, encoding="utf-8")

    settings = Settings(
        sqlite_db_path=str(tmp_path / "idx.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        index_manifest_path=str(tmp_path / "index_manifest.json"),
    )
    specs = [
        DocumentSpec(pdf_path, "byd_2025_ar", "annual_report", "比亚迪", 2025),
        DocumentSpec(csv_path, "byd_fin_summary", "financial_csv"),
    ]
    embedder = HashingEmbedder()

    try:
        # 1) 首次双策略建库
        res1 = build_indexes(specs, settings, ["fixed", "parent_child"], embedder=embedder)
        assert all(d.action == "indexed" for d in res1.docs)
        assert embedder.calls == 4  # 2 文档 × 2 策略

        # 2) 二次原样重跑：指纹全命中，0 次 Embedding 调用
        embedder.calls = 0
        res2 = build_indexes(specs, settings, ["fixed", "parent_child"], embedder=embedder)
        assert all(d.action == "skipped" for d in res2.docs)
        assert embedder.calls == 0

        # 3) 仅修改 CSV 且只重建 parent_child：PDF 不重跑，fixed 策略不受影响
        csv_path.write_text(
            _SAMPLE_CSV + "比亚迪,002594.SZ,2023,营业收入,602315354000.00,元,,byd_2025_ar,11\n",
            encoding="utf-8",
        )
        embedder.calls = 0
        res3 = build_indexes(specs, settings, ["parent_child"], embedder=embedder)
        by_doc = {d.doc_id: d for d in res3.docs}
        assert by_doc["byd_2025_ar"].action == "skipped"
        assert by_doc["byd_fin_summary"].action == "indexed" and by_doc["byd_fin_summary"].child_count == 4
        assert embedder.calls == 1

        # 校验 SQLite 与 Chroma 中 PDF 和 fixed 策略数据完好无损
        db = Database(settings.sqlite_db_path)
        store = ChromaVectorStore(settings.chroma_persist_dir)
        assert len(db.load_children("parent_child", doc_id="byd_2025_ar")) > 0
        assert len(db.load_children("fixed", doc_id="byd_fin_summary")) == 2
        assert store.count_by_doc("fixed", "byd_fin_summary") == 2
        assert store.count_by_doc("parent_child", "byd_fin_summary") == 4
        db.close()

        # 4) 仅在 parent_child 下切换 Embedding 模型：只重建 parent_child，不清空 fixed
        embedder_v2 = HashingEmbedder()
        embedder_v2.model_id = "fake-hash-v2"
        res4 = build_indexes(specs, settings, ["parent_child"], embedder=embedder_v2)
        assert all(d.action == "indexed" for d in res4.docs) and embedder_v2.calls == 2
        store = ChromaVectorStore(settings.chroma_persist_dir)
        assert store.count_by_doc("fixed", "byd_fin_summary") == 2
    finally:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()


def test_build_index_dry_run_zero_side_effects(tmp_path: Path) -> None:
    """验证 --dry-run 只解析测算，不建库、不写 manifest、不触碰外部 API。"""
    csv_path = tmp_path / "byd_fin_summary.csv"
    csv_path.write_text(_SAMPLE_CSV, encoding="utf-8")
    settings = Settings(
        sqlite_db_path=str(tmp_path / "dry.db"),
        chroma_persist_dir=str(tmp_path / "dry_chroma"),
        index_manifest_path=str(tmp_path / "dry_manifest.json"),
    )
    specs = [DocumentSpec(csv_path, "byd_fin_summary", "financial_csv")]
    res = build_indexes(specs, settings, ["fixed", "parent_child"], dry_run=True)
    assert all(d.action == "dry_run" and d.est_embed_tokens > 0 for d in res.docs)
    assert not (tmp_path / "dry.db").exists()
    assert not (tmp_path / "dry_chroma").exists()
    assert not (tmp_path / "dry_manifest.json").exists()


def test_orphan_single_row_header_cross_page_merge(tmp_path: Path) -> None:
    """回归单测：页底孤立 1 行表头（含空首列）应与次页顶数据表无缝合并。"""
    pdf_path = tmp_path / "orphan_hdr.pdf"
    doc = pymupdf.open()
    col_w = [140.0, 100.0, 100.0, 100.0]

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 710), "Three-Year R&D Investment", fontsize=11, fontname="helv")
    x = 50.0
    for val, w in zip(["", "2025", "2024", "2023"], col_w):
        p1.draw_rect(pymupdf.Rect(x, 730, x + w, 756), color=(0, 0, 0), width=0.8)
        if val:
            p1.insert_text((x + 8, 748), val, fontsize=10, fontname="helv")
        x += w

    p2 = doc.new_page(width=595, height=842)
    for r_i, row in enumerate([["R&D Amount", "4,255", "3,147", "2,624"], ["R&D Ratio", "9.44%", "8.50%", "8.63%"]]):
        x = 50.0
        y = 75.0 + r_i * 26.0
        for val, w in zip(row, col_w):
            p2.draw_rect(pymupdf.Rect(x, y, x + w, y + 26.0), color=(0, 0, 0), width=0.8)
            p2.insert_text((x + 8, y + 18), val, fontsize=10, fontname="helv")
            x += w
    doc.save(pdf_path)
    doc.close()

    pages = parse_pdf(pdf_path, doc_id="ino_test", company="汇川技术", fiscal_year=2025)
    tables = [t for p in pages for t in p.tables]
    assert len(tables) == 1
    assert tables[0].is_merged is True and (tables[0].page_start, tables[0].page_end) == (1, 2)
    assert tables[0].headers == ["项目", "2025", "2024", "2023"]
    assert tables[0].rows[0][0] == "R&D Amount" and tables[0].rows[1][1] == "9.44%"


def test_three_line_skips_year_and_rmb_unit_lines(tmp_path: Path) -> None:
    """回归单测：三线表顶部的 2025年度 / 人民币元 不应被误吸收进表格列头。"""
    pdf_path = tmp_path / "three_line_unit.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 100), "合并利润表", fontsize=11, fontname="china-s")
    page.insert_text((60, 118), "2025年度", fontsize=10, fontname="china-s")
    page.insert_text((420, 118), "人民币元", fontsize=10, fontname="china-s")
    # 使用英文/ASCII 表头与典型财务数字模拟三线无竖线报表
    page.insert_text((60, 140), "Item", fontsize=10, fontname="helv")
    page.insert_text((250, 140), "Note", fontsize=10, fontname="helv")
    page.insert_text((340, 140), "2025Y", fontsize=10, fontname="helv")
    page.insert_text((450, 140), "2024Y", fontsize=10, fontname="helv")
    rows = [
        ("Revenue", "45", "33,282,159", "36,725,749"),
        ("Cost", "45", "13,207,838", "13,547,519"),
        ("SalesExp", "47", "5,145,135", "5,282,806"),
        ("AdminExp", "48", "1,550,675", "1,599,747"),
        ("NetProfit", "59", "8,135,775", "11,668,487"),
    ]
    for i, (a, b, c, d) in enumerate(rows):
        y = 160 + i * 18
        page.insert_text((60, y), a, fontsize=10, fontname="helv")
        page.insert_text((255, y), b, fontsize=10, fontname="helv")
        page.insert_text((340, y), c, fontsize=10, fontname="helv")
        page.insert_text((450, y), d, fontsize=10, fontname="helv")
    doc.save(pdf_path)
    doc.close()

    pages = parse_pdf(pdf_path, doc_id="mr_test", company="迈瑞医疗", fiscal_year=2025)
    assert len(pages[0].tables) == 1
    tbl = pages[0].tables[0]
    assert tbl.strategy == "three_line"
    assert tbl.headers == ["Item", "Note", "2025Y", "2024Y"]
    assert all("2025年度" not in h for h in tbl.headers)
