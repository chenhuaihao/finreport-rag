"""原生数字文本 PDF 解析器（pymupdf 抽正文与版面 + pdfplumber 抽表格 + 行级去重）。"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from app.ingest.table_extractor import (
    RawPageTable,
    can_merge_cross_page,
    extract_page_raw_tables,
    merge_into_table,
    render_table_markdown,
    split_header_and_rows,
)
from app.schemas.document import BBox, ParsedBlock, ParsedPage, ParsedTable

# 章节、页脚、勾选噪音行与审计报表页底固定注脚正则
_SECTION_RE = re.compile(r"^(第[一二三四五六七八九十百]+节\s+\S.+|[一二三四五六七八九十]+、\s*\S.+)$")
_PAGE_NUM_RE = re.compile(r"^(?:\d{1,4}|第\s*\d{1,4}\s*页(?:\s*/\s*共\s*\d+\s*页)?)$")
_HEADER_FALLBACK_RE = re.compile(r"年度报告全文|半年度报告全文|年度报告摘要")
_TOC_DOTS_RE = re.compile(r"(?:\.{3,}|…{2,}|·{3,})")
_CHECKBOX_NOISE_RE = re.compile(r"^[\s√□☑☐\uf052\uf0fe\uf0a3\uf078]*(?:适用|不适用|是|否)(?:[\s√□☑☐\uf052\uf0fe\uf0a3\uf078]+(?:适用|不适用|是|否))*$")
_STMT_FOOTER_RE = re.compile(r"^后附财务报表附注为本财务报表的组成部分")
_UNIT_LINE_RE = re.compile(r"(?:单位(?:为)?[：:]\s*(?:人民币)?(?:元|千元|万元|亿元|辆|台|股)|人民币(?:千|万|亿)?元)")


def _load_page_map(page_map_path: str | Path | None, total_pages: int) -> list[int]:
    """加载样张原始页码映射；未传时默认 1..total_pages。"""
    if not page_map_path:
        return list(range(1, total_pages + 1))
    data = json.loads(Path(page_map_path).read_text(encoding="utf-8"))
    pages = data.get("original_pages_1based")
    if not isinstance(pages, list) or len(pages) != total_pages:
        raise ValueError(f"页码映射长度与 PDF 页数不匹配: {len(pages) if isinstance(pages, list) else None} != {total_pages}")
    return [int(p) for p in pages]


def _extract_visual_lines(fitz_page: pymupdf.Page) -> list[tuple[BBox, str]]:
    """以行级粒度提取正文与坐标，避免表格上方紧邻标题被 PyMuPDF 吞进大 block。"""
    lines: list[tuple[BBox, str]] = []
    page_dict = fitz_page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", "")).strip()
            if not text:
                continue
            bbox = tuple(float(v) for v in line["bbox"])
            lines.append((bbox, text))
    lines.sort(key=lambda item: (round(item[0][1], 1), round(item[0][0], 1)))
    return lines


def _detect_repeated_headers(all_page_lines: list[list[tuple[BBox, str]]], page_heights: list[float]) -> set[str]:
    """统计文档顶部区域高频重复出现的页眉文本（出现率 >= 30%）。"""
    counter: Counter[str] = Counter()
    for lines, height in zip(all_page_lines, page_heights):
        top_cut = max(60.0, height * 0.095)
        seen_on_page: set[str] = set()
        for bbox, text in lines:
            if bbox[3] <= top_cut:
                norm = re.sub(r"\s+", "", text)
                seen_on_page.add(norm)
        for norm in seen_on_page:
            counter[norm] += 1
    threshold = max(2, int(len(all_page_lines) * 0.30))
    return {txt for txt, cnt in counter.items() if cnt >= threshold}


def _is_header_or_footer(bbox: BBox, text: str, page_height: float, repeated_headers: set[str]) -> bool:
    """判断文本行是否属于页眉或页脚页码。"""
    top_cut = max(60.0, page_height * 0.095)
    bot_cut = page_height * 0.88
    norm = re.sub(r"\s+", "", text)
    if bbox[3] <= top_cut and (norm in repeated_headers or bool(_HEADER_FALLBACK_RE.search(norm))):
        return True
    if bbox[1] >= bot_cut and bool(_PAGE_NUM_RE.match(text.strip())):
        return True
    return False


def _is_toc_page(lines: list[tuple[BBox, str]], page_no: int) -> bool:
    """识别前 15 页内的目录页（点状引导符 >= 5 行，或含“目录”且章节条目密集）。"""
    if page_no > 15:
        return False
    dot_lines = sum(1 for _, txt in lines if _TOC_DOTS_RE.search(txt))
    if dot_lines >= 5:
        return True
    joined = "\n".join(txt for _, txt in lines[:20])
    section_hits = sum(1 for _, txt in lines if re.search(r"第[一二三四五六七八九十]+节", txt))
    return bool(re.search(r"目\s*录", joined)) and section_hits >= 4


def _line_inside_any_table(bbox: BBox, table_bboxes: list[BBox], pad: float = 2.0) -> bool:
    """判定正文行中心点或高重叠区域是否落入本页任意表格 BBox 内。"""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    line_area = max((x1 - x0) * (y1 - y0), 1e-6)
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - pad) <= cx <= (tx1 + pad) and (ty0 - pad) <= cy <= (ty1 + pad):
            return True
        ix = max(0.0, min(x1, tx1 + pad) - max(x0, tx0 - pad))
        iy = max(0.0, min(y1, ty1 + pad) - max(y0, ty0 - pad))
        if (ix * iy) / line_area >= 0.50:
            return True
    return False


def _infer_table_title(table_bbox: BBox, text_lines: list[tuple[BBox, str]], prev_table_bottom: float) -> str:
    """向上回溯表格上方 100pt 内的 1~2 行有效正文，抓取表题与计量单位（自动跳过勾选框行）。"""
    candidates: list[str] = []
    for bbox, txt in reversed(text_lines):
        if bbox[3] > table_bbox[1] + 2.0:
            continue
        if bbox[1] < max(prev_table_bottom, table_bbox[1] - 100.0):
            break
        cleaned = re.sub(r"[\uf052\uf0fe\uf0a3\uf078]", "", txt).strip()
        if not cleaned or _CHECKBOX_NOISE_RE.match(txt) or "追溯调整或重述以前年度" in cleaned:
            continue
        if len(cleaned) <= 80:
            candidates.append(cleaned)
        if len(candidates) >= 2:
            break
    candidates.reverse()
    return " | ".join(candidates)


def _section_at_y(page_start_section: str, body_lines: list[tuple[BBox, str]], y_pos: float) -> str:
    """按纵坐标回溯该元素上方最近的有效章节标题，避免误用页末章节名。"""
    sec = page_start_section
    for bbox, txt in body_lines:
        if bbox[1] > y_pos:
            break
        if _SECTION_RE.match(txt) and len(txt) <= 45:
            sec = txt
    return sec


def _group_text_blocks(lines: list[tuple[BBox, str]], table_ys: list[float], page_no: int, section: str) -> list[ParsedBlock]:
    """将去重后的正文行按表格分隔与行距重组成段落块。"""
    if not lines:
        return []
    blocks: list[ParsedBlock] = []
    cur_lines: list[tuple[BBox, str]] = [lines[0]]

    def flush(buf: list[tuple[BBox, str]]) -> None:
        text = "\n".join(t for _, t in buf).strip()
        if not text:
            return
        bbox: BBox = (
            min(b[0] for b, _ in buf),
            min(b[1] for b, _ in buf),
            max(b[2] for b, _ in buf),
            max(b[3] for b, _ in buf),
        )
        blocks.append(ParsedBlock(block_type="text", text=text, page_no=page_no, page_end=page_no, section=section, bbox=bbox))

    for prev, curr in zip(lines, lines[1:]):
        crossed_table = any(prev[0][3] <= ty <= curr[0][1] for ty in table_ys)
        large_gap = (curr[0][1] - prev[0][3]) > 22.0
        if crossed_table or large_gap:
            flush(cur_lines)
            cur_lines = [curr]
        else:
            cur_lines.append(curr)
    flush(cur_lines)
    return blocks


def parse_pdf(
    pdf_path: str | Path,
    doc_id: str,
    company: str,
    fiscal_year: int,
    page_map_path: str | Path | None = None,
) -> list[ParsedPage]:
    """解析原生数字文本年报 PDF，输出清洗去重并合并跨页续表后的页面列表。"""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_file}")

    with pymupdf.open(pdf_file) as fitz_doc, pdfplumber.open(pdf_file) as plumber_doc:
        total = len(fitz_doc)
        page_nos = _load_page_map(page_map_path, total)
        all_lines = [_extract_visual_lines(fitz_doc[i]) for i in range(total)]
        heights = [float(fitz_doc[i].rect.height) for i in range(total)]
        repeated_headers = _detect_repeated_headers(all_lines, heights)

        parsed_pages: list[ParsedPage] = []
        current_section = ""
        section_unit_note = ""
        last_page_tail_table: tuple[ParsedTable, RawPageTable, int] | None = None

        for idx in range(total):
            page_no = page_nos[idx]
            fitz_page = fitz_doc[idx]
            p_width, p_height = float(fitz_page.rect.width), heights[idx]
            body_top, body_bottom = max(55.0, p_height * 0.07), p_height * 0.90
            page_start_section = current_section

            kept_lines: list[tuple[BBox, str]] = []
            removed_hf = 0
            for bbox, txt in all_lines[idx]:
                if _is_header_or_footer(bbox, txt, p_height, repeated_headers):
                    removed_hf += 1
                else:
                    kept_lines.append((bbox, txt))

            if _is_toc_page(kept_lines, page_no):
                parsed_pages.append(
                    ParsedPage(
                        doc_id=doc_id, company=company, fiscal_year=fiscal_year,
                        page_no=page_no, section="目录", is_toc=True,
                        page_width=p_width, page_height=p_height,
                        removed_header_footer_lines=removed_hf,
                    )
                )
                last_page_tail_table = None
                continue

            raw_tables = extract_page_raw_tables(plumber_doc.pages[idx], body_top, body_bottom)
            table_bboxes = [t.bbox for t in raw_tables]

            # 过滤落入表格区域的重复正文行，同时跟踪本页最新章节标题与报表默认单位
            body_lines: list[tuple[BBox, str]] = []
            deduped_cnt = 0
            for bbox, txt in kept_lines:
                if _line_inside_any_table(bbox, table_bboxes):
                    deduped_cnt += 1
                    continue
                body_lines.append((bbox, txt))
                if _SECTION_RE.match(txt) and len(txt) <= 45:
                    if txt != current_section:
                        current_section = txt
                        section_unit_note = ""
                if "财务报表" in current_section and _UNIT_LINE_RE.search(txt) and len(txt) <= 35:
                    section_unit_note = txt

            # 标记各表格上下是否存在实质正文（忽略审计报表页底“后附财务报表附注...”固定注脚）
            for t in raw_tables:
                t.has_text_above = any(b[3] < t.bbox[1] - 2.0 and not _STMT_FOOTER_RE.match(tx) for b, tx in body_lines)
                t.has_text_below = any(b[1] > t.bbox[3] + 2.0 and not _STMT_FOOTER_RE.match(tx) for b, tx in body_lines)

            page_tables: list[ParsedTable] = []
            new_tail_candidate: tuple[ParsedTable, RawPageTable, int] | None = None
            prev_tbl_bottom = body_top

            for ti, raw_t in enumerate(raw_tables):
                if ti == 0 and last_page_tail_table is not None:
                    prev_tbl, prev_raw, prev_pno = last_page_tail_table
                    if can_merge_cross_page(prev_tbl, prev_raw, raw_t, prev_pno, page_no):
                        merge_into_table(prev_tbl, raw_t, page_no, prev_raw=prev_raw)
                        # 同步刷新起始页 ParsedBlock 里的表格文本，确保切分器读到最新完整表
                        for prev_page in reversed(parsed_pages):
                            if prev_page.page_no == prev_tbl.page_start:
                                for blk in prev_page.blocks:
                                    if blk.table and blk.table.table_id == prev_tbl.table_id:
                                        blk.text = prev_tbl.markdown
                                        blk.page_end = prev_tbl.page_end
                                break
                        new_tail_candidate = (prev_tbl, raw_t, page_no)
                        prev_tbl_bottom = raw_t.bbox[3]
                        continue

                tbl_section = _section_at_y(page_start_section, body_lines, raw_t.bbox[1])
                headers, data_rows = (list(raw_t.rows[0]), []) if raw_t.is_orphan_header else split_header_and_rows(raw_t.rows)
                title = _infer_table_title(raw_t.bbox, body_lines, prev_tbl_bottom)
                if section_unit_note and "财务报表" in tbl_section and not _UNIT_LINE_RE.search(title):
                    title = f"{title} | {section_unit_note}" if title else section_unit_note
                md = render_table_markdown(title, headers, data_rows)
                tbl_obj = ParsedTable(
                    table_id=f"{doc_id}_p{page_no}_t{ti}",
                    doc_id=doc_id, page_start=page_no, page_end=page_no,
                    section=tbl_section, title=title, headers=headers,
                    rows=data_rows, markdown=md, bbox=raw_t.bbox,
                    bboxes_by_page={page_no: raw_t.bbox},
                    strategy=raw_t.strategy,  # type: ignore[arg-type]
                )
                page_tables.append(tbl_obj)
                new_tail_candidate = (tbl_obj, raw_t, page_no)
                prev_tbl_bottom = raw_t.bbox[3]

            text_blocks = _group_text_blocks(body_lines, [t.bbox[1] for t in raw_tables], page_no, page_start_section)
            for tb in text_blocks:
                tb.section = _section_at_y(page_start_section, body_lines, tb.bbox[1])
            table_blocks = [
                ParsedBlock(
                    block_type="table", text=t.markdown, page_no=t.page_start,
                    page_end=t.page_end, section=t.section, bbox=t.bbox, table=t,
                )
                for t in page_tables
            ]
            ordered_blocks = sorted(text_blocks + table_blocks, key=lambda b: b.bbox[1])

            parsed_pages.append(
                ParsedPage(
                    doc_id=doc_id, company=company, fiscal_year=fiscal_year,
                    page_no=page_no, section=current_section, is_toc=False,
                    page_width=p_width, page_height=p_height,
                    blocks=ordered_blocks, tables=page_tables,
                    removed_header_footer_lines=removed_hf,
                    deduped_table_text_lines=deduped_cnt,
                )
            )
            last_page_tail_table = new_tail_candidate

        # 清理未能与次页合并的孤立 0 数据行表头，防止污染最终切片
        for page in parsed_pages:
            empty_ids = {t.table_id for t in page.tables if t.row_count == 0}
            if empty_ids:
                page.tables = [t for t in page.tables if t.table_id not in empty_ids]
                page.blocks = [b for b in page.blocks if not (b.table and b.table.table_id in empty_ids)]

    return parsed_pages
