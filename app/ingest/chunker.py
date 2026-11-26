"""双模式文档切分器：FixedWindowChunker（基线）与 ParentChildChunker（父子+表格原子保护）。"""

from __future__ import annotations

import re

from app.ingest.table_extractor import render_table_markdown
from app.schemas.document import ChildChunk, ParentChunk, ParsedPage, ParsedTable

# 优先按中文句末标点与换行符切分正文，避免句子从词中间断开
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")


def _split_text_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    """按自然句界切分长文本并保留重叠窗口；单句超长时退化为定长滑窗。"""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    units = [u for u in _SENTENCE_SPLIT_RE.split(cleaned) if u]
    chunks: list[str] = []
    buf = ""
    for unit in units:
        if len(unit) > max_chars:
            if buf.strip():
                chunks.append(buf.strip())
                buf = ""
            step = max(1, max_chars - overlap)
            for start in range(0, len(unit), step):
                part = unit[start : start + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        if len(buf) + len(unit) <= max_chars:
            buf += unit
        else:
            if buf.strip():
                chunks.append(buf.strip())
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = tail + unit
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


class FixedWindowChunker:
    """Config A/C 基线切分器：500 字机械滑窗，不感知也不保护表格边界。"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, pages: list[ParsedPage]) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """将所有非目录页拼成字符流并按固定窗口机械切分，返回 (parents, children)。"""
        valid_pages = [p for p in pages if not p.is_toc]
        if not valid_pages:
            return [], []

        doc_id = valid_pages[0].doc_id
        company = valid_pages[0].company
        fiscal_year = valid_pages[0].fiscal_year

        # 记录每段内容在总字符流中的 [start, end) 区间，便于反查页码与章节
        segments: list[tuple[int, int, int, int, str, str]] = []
        parts: list[str] = []
        cursor = 0
        for page in valid_pages:
            for blk in page.blocks:
                txt = blk.text.strip()
                if not txt:
                    continue
                seg_text = txt + "\n\n"
                end = cursor + len(seg_text)
                segments.append((cursor, end, blk.page_no, blk.page_end, blk.section, blk.block_type))
                parts.append(seg_text)
                cursor = end

        full_text = "".join(parts)
        step = self.chunk_size - self.chunk_overlap
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        for idx, start in enumerate(range(0, len(full_text), step)):
            end = min(len(full_text), start + self.chunk_size)
            piece = full_text[start:end].strip()
            if not piece:
                continue
            overlapped = [s for s in segments if s[1] > start and s[0] < end]
            p_start = min(s[2] for s in overlapped) if overlapped else valid_pages[0].page_no
            p_end = max(s[3] for s in overlapped) if overlapped else p_start
            section = overlapped[0][4] if overlapped else ""
            ctype = "table" if any(s[5] == "table" for s in overlapped) else "text"
            cid = f"{doc_id}_fixed_{idx:05d}"

            parents.append(
                ParentChunk(
                    parent_id=cid, doc_id=doc_id, company=company, fiscal_year=fiscal_year,
                    page_no=p_start, page_end=p_end, section=section, content_type=ctype,
                    content=piece, char_count=len(piece), metadata={"strategy": "fixed"},
                )
            )
            children.append(
                ChildChunk(
                    chunk_id=cid, parent_id=cid, strategy="fixed", doc_id=doc_id,
                    company=company, fiscal_year=fiscal_year, page_no=p_start, page_end=p_end,
                    section=section, content_type=ctype, content=piece, char_count=len(piece),
                )
            )
            if end >= len(full_text):
                break
        return parents, children


class ParentChildChunker:
    """Config B/D 生产切分器：正文父子分层 + 表格原子保护（绝不腰斩行、子块自带表头）。"""

    def __init__(
        self,
        parent_text_size: int = 1000,
        parent_text_overlap: int = 120,
        child_text_size: int = 300,
        child_text_overlap: int = 50,
        parent_table_max_chars: int = 2400,
        child_table_max_chars: int = 450,
    ) -> None:
        self.parent_text_size = parent_text_size
        self.parent_text_overlap = parent_text_overlap
        self.child_text_size = child_text_size
        self.child_text_overlap = child_text_overlap
        self.parent_table_max_chars = parent_table_max_chars
        self.child_table_max_chars = child_table_max_chars

    @staticmethod
    def _group_rows_by_budget(title: str, headers: list[str], rows: list[list[str]], max_chars: int) -> list[list[list[str]]]:
        """仅在完整行边界切分表格行组，确保任何一行绝不被腰斩。"""
        if not rows:
            return [[]]
        base_len = len(render_table_markdown(title, headers, [])) + 2
        groups: list[list[list[str]]] = []
        cur_group: list[list[str]] = []
        cur_len = base_len

        for row in rows:
            row_len = sum(len(c) for c in row) + len(row) * 3 + 4
            if cur_group and cur_len + row_len > max_chars:
                groups.append(cur_group)
                cur_group = [row]
                cur_len = base_len + row_len
            else:
                cur_group.append(row)
                cur_len += row_len
        if cur_group:
            groups.append(cur_group)
        return groups

    def _emit_table_chunks(
        self,
        table: ParsedTable,
        company: str,
        fiscal_year: int,
        p_idx: int,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> int:
        """为表格生成原子保护父块与带表头子块，返回更新后的父块序号。"""
        parent_row_groups = self._group_rows_by_budget(
            table.title, table.headers, table.rows, self.parent_table_max_chars
        )
        prefix = f"[{company} {fiscal_year}年报 | {table.section or '正文'} | P.{table.page_start}"
        prefix += f"-P.{table.page_end}]" if table.page_end > table.page_start else "]"

        for p_sub, p_rows in enumerate(parent_row_groups):
            pid = f"{table.doc_id}_pc_p{p_idx:05d}"
            p_idx += 1
            p_md = render_table_markdown(table.title, table.headers, p_rows)
            p_content = f"{prefix}\n{p_md}"
            parents.append(
                ParentChunk(
                    parent_id=pid, doc_id=table.doc_id, company=company, fiscal_year=fiscal_year,
                    page_no=table.page_start, page_end=table.page_end, section=table.section,
                    content_type="table", table_title=table.title, content=p_content,
                    char_count=len(p_content),
                    metadata={"table_id": table.table_id, "part": p_sub, "total_parts": len(parent_row_groups)},
                )
            )
            child_row_groups = self._group_rows_by_budget(
                table.title, table.headers, p_rows, self.child_table_max_chars
            )
            for c_sub, c_rows in enumerate(child_row_groups):
                c_md = render_table_markdown(table.title, table.headers, c_rows)
                c_content = f"{prefix}\n{c_md}"
                children.append(
                    ChildChunk(
                        chunk_id=f"{pid}_c{c_sub:03d}", parent_id=pid, strategy="parent_child",
                        doc_id=table.doc_id, company=company, fiscal_year=fiscal_year,
                        page_no=table.page_start, page_end=table.page_end, section=table.section,
                        content_type="table", content=c_content, char_count=len(c_content),
                    )
                )
        return p_idx

    def _emit_text_buffer(
        self,
        buf_items: list[tuple[str, int, str]],
        doc_id: str,
        company: str,
        fiscal_year: int,
        p_idx: int,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> int:
        """将同章节连续正文聚合成父块并下切子块，遇到表格或章节切换时立刻刷盘。"""
        if not buf_items:
            return p_idx
        section = buf_items[0][2]
        p_start = min(item[1] for item in buf_items)
        p_end = max(item[1] for item in buf_items)
        merged = "\n\n".join(item[0] for item in buf_items)

        for p_text in _split_text_with_overlap(merged, self.parent_text_size, self.parent_text_overlap):
            pid = f"{doc_id}_pc_p{p_idx:05d}"
            p_idx += 1
            parents.append(
                ParentChunk(
                    parent_id=pid, doc_id=doc_id, company=company, fiscal_year=fiscal_year,
                    page_no=p_start, page_end=p_end, section=section, content_type="text",
                    content=p_text, char_count=len(p_text), metadata={"strategy": "parent_child"},
                )
            )
            prefix = f"[{company} {fiscal_year}年报 | {section or '正文'} | P.{p_start}"
            prefix += f"-P.{p_end}]\n" if p_end > p_start else "]\n"
            for c_sub, c_text in enumerate(_split_text_with_overlap(p_text, self.child_text_size, self.child_text_overlap)):
                full_c = prefix + c_text
                children.append(
                    ChildChunk(
                        chunk_id=f"{pid}_c{c_sub:03d}", parent_id=pid, strategy="parent_child",
                        doc_id=doc_id, company=company, fiscal_year=fiscal_year,
                        page_no=p_start, page_end=p_end, section=section, content_type="text",
                        content=full_c, char_count=len(full_c),
                    )
                )
        return p_idx

    def chunk(self, pages: list[ParsedPage]) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """执行父子分层切分：正文按章节聚合、表格独立原子保护。"""
        valid_pages = [p for p in pages if not p.is_toc]
        if not valid_pages:
            return [], []

        doc_id = valid_pages[0].doc_id
        company = valid_pages[0].company
        fiscal_year = valid_pages[0].fiscal_year
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        text_buf: list[tuple[str, int, str]] = []
        buf_len = 0
        p_idx = 0

        for page in valid_pages:
            for blk in page.blocks:
                if blk.block_type == "table" and blk.table is not None:
                    p_idx = self._emit_text_buffer(text_buf, doc_id, company, fiscal_year, p_idx, parents, children)
                    text_buf, buf_len = [], 0
                    p_idx = self._emit_table_chunks(blk.table, company, fiscal_year, p_idx, parents, children)
                    continue

                txt = blk.text.strip()
                if not txt:
                    continue
                # 章节变化或缓冲区达到父块上限时，先输出当前正文父块
                section_changed = bool(text_buf) and blk.section != text_buf[0][2]
                if section_changed or (text_buf and buf_len + len(txt) > self.parent_text_size):
                    p_idx = self._emit_text_buffer(text_buf, doc_id, company, fiscal_year, p_idx, parents, children)
                    text_buf, buf_len = [], 0
                text_buf.append((txt, blk.page_no, blk.section))
                buf_len += len(txt)

        self._emit_text_buffer(text_buf, doc_id, company, fiscal_year, p_idx, parents, children)
        return parents, children
