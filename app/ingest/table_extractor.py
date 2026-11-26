"""财报 PDF 表格抽取、表头展平、Markdown 渲染与跨页续表合并。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.schemas.document import BBox, ParsedTable

# 识别财报金额、百分比、括号负数与占位短横线（用于三线表与表头/数据行区分）
_NUM_TOKEN_RE = re.compile(
    r"^[\(\（\-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?[\)\）]?$|^[-—–]$"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class RawPageTable:
    """单页内尚未跨页合并的原始表格矩阵与版面位置信息。"""

    rows: list[list[str]]
    bbox: BBox
    strategy: str
    page_height: float
    title: str = ""
    has_text_above: bool = False
    has_text_below: bool = False


def clean_cell(text: str | None) -> str:
    """清洗单元格换行、空白与 Markdown 管道符，保持中文紧贴与英文空格。"""
    if not text:
        return ""
    parts = [line.strip() for line in str(text).splitlines() if line.strip()]
    if not parts:
        return ""
    merged = parts[0]
    for seg in parts[1:]:
        # 中文折行直接拼接不加多余空格，英文/数字折行保留单空格
        if _CJK_RE.search(merged[-1]) or _CJK_RE.search(seg[0]):
            merged += seg
        else:
            merged += " " + seg
    merged = re.sub(r"\s{2,}", " ", merged).strip()
    return merged.replace("|", r"\|")


def _is_numeric_cell(cell: str) -> bool:
    s = cell.strip()
    return bool(s) and bool(_NUM_TOKEN_RE.match(s))


def _keep_table_edge_obj(obj: dict[str, Any]) -> bool:
    """过滤 Word/WPS 纯填充底纹大矩形，避免 pdfplumber 误切出 5.4pt 空裂列。"""
    if obj.get("object_type") == "rect":
        is_wide = obj.get("width", 0.0) > 2.5 and obj.get("height", 0.0) > 2.5
        if is_wide and not obj.get("stroke", False):
            return False
    return True


def _normalize_matrix(raw_rows: list[list[str | None]]) -> list[list[str]]:
    """清洗单元格并剔除全空行与全空列。"""
    cleaned = [[clean_cell(c) for c in row] for row in raw_rows if row]
    cleaned = [r for r in cleaned if any(c for c in r)]
    if not cleaned:
        return []
    col_n = max(len(r) for r in cleaned)
    padded = [r + [""] * (col_n - len(r)) for r in cleaned]
    keep_cols = [c for c in range(col_n) if any(row[c] for row in padded)]
    return [[row[c] for c in keep_cols] for row in padded] if keep_cols else []


def _extract_grid_tables(page: Any, body_top: float, body_bottom: float) -> list[RawPageTable]:
    """主策略：去除无描边底纹盒后用精确容差抽取网格线表格。"""
    filtered = page.filter(_keep_table_edge_obj)
    found = filtered.find_tables({"snap_tolerance": 3, "join_tolerance": 3})
    results: list[RawPageTable] = []
    for tbl in found:
        x0, top, x1, bottom = (float(v) for v in tbl.bbox)
        if bottom <= body_top or top >= body_bottom:
            continue
        matrix = _normalize_matrix(tbl.extract() or [])
        if len(matrix) < 2 or len(matrix[0]) < 2:
            continue
        results.append(RawPageTable(matrix, (x0, top, x1, bottom), "grid", float(page.height)))
    results.sort(key=lambda t: t.bbox[1])
    return results


def _group_words_to_lines(words: list[dict[str, Any]], y_tol: float = 3.5) -> list[list[dict[str, Any]]]:
    """将词块按视觉纵坐标聚类成行，并粘合被拆开的会计负数右括号。"""
    lines: list[list[dict[str, Any]]] = []
    for w in sorted(words, key=lambda x: (float(x["top"]), float(x["x0"]))):
        if lines and abs(float(w["top"]) - float(lines[-1][0]["top"])) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    glued_lines: list[list[dict[str, Any]]] = []
    for line in lines:
        line.sort(key=lambda x: float(x["x0"]))
        merged: list[dict[str, Any]] = []
        for w in line:
            txt = str(w["text"]).strip()
            if not txt:
                continue
            if merged:
                prev = merged[-1]
                gap = float(w["x0"]) - float(prev["x1"])
                # 粘合被拆分的负数右括号（如 "(649,350" + ")"）或极近中文词片段
                if (txt in (")", "）") and str(prev["text"]).startswith(("(", "（")) and gap < 20.0) or (
                    gap < 2.5 and not (_is_numeric_cell(prev["text"]) and _is_numeric_cell(txt))
                ):
                    prev["text"] = str(prev["text"]) + txt
                    prev["x1"] = max(float(prev["x1"]), float(w["x1"]))
                    continue
            merged.append(dict(w, text=txt))
        if merged:
            glued_lines.append(merged)
    return glued_lines


def _extract_three_line_tables(page: Any, body_top: float, body_bottom: float) -> list[RawPageTable]:
    """兜底策略：针对审计财务报表等无竖线三线表，基于数据行 X 投影间隙切列。"""
    words = [
        w for w in page.extract_words(keep_blank_chars=False, use_text_flow=False)
        if float(w["bottom"]) > body_top and float(w["top"]) < body_bottom
    ]
    lines = _group_words_to_lines(words)
    if len(lines) < 5:
        return []

    def is_data_line(line: list[dict[str, Any]]) -> bool:
        nums = [w for w in line if _is_numeric_cell(w["text"])]
        if len(nums) < 2:
            return False
        # 至少包含一个带千分位/小数/百分号/短横线的典型财务数值，且列间存在明显空白
        has_fin = any(("," in w["text"] or "." in w["text"] or w["text"] in ("-", "—")) for w in nums)
        gaps = [float(line[i + 1]["x0"]) - float(line[i]["x1"]) for i in range(len(line) - 1)]
        return has_fin and bool(gaps) and max(gaps) >= 12.0

    data_idxs = [i for i, ln in enumerate(lines) if is_data_line(ln)]
    if len(data_idxs) < 4:
        return []

    start_idx = max(0, data_idxs[0] - 2)
    # 向前吸收紧邻的列头行（排除章节标题和单位说明行）
    while start_idx < data_idxs[0]:
        line_txt = "".join(w["text"] for w in lines[start_idx])
        if re.match(r"^[一二三四五六七八九十\d]+[、.]", line_txt) or "单位" in line_txt:
            start_idx += 1
        else:
            break
    end_idx = data_idxs[-1]
    table_lines = lines[start_idx : end_idx + 1]

    # 在纯数据行上做 1pt 精度 X 轴投影，找出列间空白沟槽
    width = int(float(page.width)) + 2
    occ = [0] * width
    for idx in data_idxs:
        for w in lines[idx]:
            x0 = max(0, int(float(w["x0"])))
            x1 = min(width - 1, int(float(w["x1"])) + 1)
            for x in range(x0, x1):
                occ[x] += 1
    min_gap = 2 if float(page.width) > 700 else 6
    cuts: list[float] = []
    in_gap, gap_start = False, 0
    seen_data = False
    for x, count in enumerate(occ):
        if count > 0:
            if in_gap and seen_data and (x - gap_start) >= min_gap:
                cuts.append((gap_start + x) / 2.0)
            seen_data = True
            in_gap = False
        elif seen_data and not in_gap:
            in_gap, gap_start = True, x
    if not cuts:
        return []

    bounds = [0.0] + cuts + [float(page.width) + 1.0]
    matrix: list[list[str]] = []
    for ln in table_lines:
        row = [""] * (len(bounds) - 1)
        for w in ln:
            cx = (float(w["x0"]) + float(w["x1"])) / 2.0
            for ci in range(len(row)):
                if bounds[ci] <= cx < bounds[ci + 1]:
                    row[ci] = f"{row[ci]} {w['text']}".strip() if row[ci] else w["text"]
                    break
        matrix.append(row)
    matrix = _normalize_matrix(matrix)
    # 合并三线表最左列独立序号列（如“一、”“二、”与科目名称拆成两列的情况）
    if len(matrix) >= 2 and len(matrix[0]) >= 3 and not matrix[0][0]:
        marker_re = re.compile(r"^(?:[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|\([一二三四五六七八九十]+\)|\d+[、.]?)$")
        col0_vals = [r[0] for r in matrix[1:] if r[0]]
        if col0_vals and all(marker_re.match(v) for v in col0_vals):
            matrix = [[f"{r[0]}{r[1]}".strip()] + r[2:] for r in matrix]
    if len(matrix) < 4 or len(matrix[0]) < 2:
        return []

    all_w = [w for ln in table_lines for w in ln]
    bbox: BBox = (
        min(float(w["x0"]) for w in all_w),
        min(float(w["top"]) for w in all_w),
        max(float(w["x1"]) for w in all_w),
        max(float(w["bottom"]) for w in all_w),
    )
    return [RawPageTable(matrix, bbox, "three_line", float(page.height))]


def extract_page_raw_tables(page: Any, body_top: float, body_bottom: float) -> list[RawPageTable]:
    """抽取单页表格：优先网格线主策略，无多列网格表时自动回退三线表策略。"""
    grid_tables = _extract_grid_tables(page, body_top, body_bottom)
    if grid_tables:
        return grid_tables
    return _extract_three_line_tables(page, body_top, body_bottom)


def split_header_and_rows(matrix: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """自动识别 1~2 行复合表头并展平，返回 (headers, data_rows)。"""
    if not matrix:
        return [], []
    if len(matrix) == 1:
        return matrix[0], []

    r0, r1 = matrix[0], matrix[1]
    r1_num_cnt = sum(1 for c in r1 if _is_numeric_cell(c))
    r0_has_empty = any(not c for c in r0[1:])
    r1_has_empty = any(not c for c in r1)
    # 满足两行复合表头特征：第2行无财务数字，且第1或第2行存在合并单元格留空，或含“(经重述)”副标题
    is_two_row_hdr = r1_num_cnt == 0 and (
        (r0_has_empty and any(c for c in r1[1:]))
        or (r1_has_empty and any("重述" in c or "金额" in c or "比重" in c or "本期" in c for c in r1))
    )
    if is_two_row_hdr and len(matrix) >= 3:
        headers: list[str] = []
        last_parent = ""
        for c0, c1 in zip(r0, r1):
            if c0:
                last_parent = c0
            if c0 and c1:
                sep = "" if c1.startswith(("（", "(")) else "-"
                headers.append(f"{c0}{sep}{c1}")
            elif c1:
                headers.append(f"{last_parent}-{c1}" if last_parent else c1)
            else:
                headers.append(c0)
        data_rows = matrix[2:]
    else:
        headers = list(r0)
        data_rows = matrix[1:]

    # 首列表头留空但下方有科目名称时补全为“项目”
    if headers and not headers[0] and any(r[0] for r in data_rows):
        headers[0] = "项目"
    headers = [h if h else f"列{i + 1}" for i, h in enumerate(headers)]
    return headers, data_rows


def render_table_markdown(title: str, headers: list[str], rows: list[list[str]]) -> str:
    """将表题、展平表头与数据行渲染为标准 Markdown 表格。"""
    if not headers:
        return ""
    col_n = len(headers)
    lines: list[str] = []
    if title:
        lines.append(f"**{title}**")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * col_n) + " |")
    for row in rows:
        padded = (row + [""] * col_n)[:col_n]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _merge_continuation_rows(prev_rows: list[list[str]], curr_matrix: list[list[str]], prev_headers: list[str]) -> list[list[str]]:
    """把续表矩阵合并到前表数据行，自动去重重复表头并粘合跨页断行。"""
    if not curr_matrix:
        return prev_rows
    rows = [list(r) for r in prev_rows]
    start = 0

    # 情况 A：续表首行与原表头重复（或后半列日期表头一致，如资产负债表次页重复表头）
    c0 = curr_matrix[0]
    norm_prev = [h.replace(" ", "") for h in prev_headers]
    norm_c0 = [c.replace(" ", "") for c in c0]
    if len(norm_c0) == len(norm_prev):
        matches = sum(1 for a, b in zip(norm_prev, norm_c0) if a and b and (a == b or b in a))
        if matches >= max(2, len(norm_prev) - 1):
            # 若首列为不同大类标题（如“负债”续“资产”），将其保留为分组分隔行
            if c0[0] and c0[0] != prev_headers[0] and c0[0] != "项目":
                rows.append([c0[0]] + [""] * (len(prev_headers) - 1))
            start = 1
            if start < len(curr_matrix) and all(not _is_numeric_cell(c) for c in curr_matrix[start]) and any(
                "重述" in c for c in curr_matrix[start]
            ):
                start += 1

    # 情况 B：无重复表头，且续表首行是上一页末行被分页截断的残行
    if start == 0 and rows and curr_matrix:
        first = curr_matrix[0]
        last = rows[-1]
        col_n = len(last)
        first_padded = (first + [""] * col_n)[:col_n]
        only_col0_continuation = bool(first_padded[0]) and all(not c for c in first_padded[1:]) and any(last[1:])
        leading_empty_continuation = (not first_padded[0]) and any(first_padded[1:])
        if only_col0_continuation or leading_empty_continuation:
            for ci in range(col_n):
                if first_padded[ci]:
                    if not last[ci]:
                        last[ci] = first_padded[ci]
                    elif _CJK_RE.search(last[ci][-1]) or _CJK_RE.search(first_padded[ci][0]):
                        last[ci] += first_padded[ci]
                    else:
                        last[ci] += " " + first_padded[ci]
            start = 1

    col_n = len(prev_headers)
    for r in curr_matrix[start:]:
        rows.append((r + [""] * col_n)[:col_n])
    return rows


def can_merge_cross_page(prev_tbl: ParsedTable, prev_raw: RawPageTable, curr_raw: RawPageTable, prev_page_no: int, curr_page_no: int) -> bool:
    """判定当前页首个表格是否为上一页末尾表格的跨页续表。"""
    if curr_page_no != prev_page_no + 1:
        return False
    if prev_raw.has_text_below or curr_raw.has_text_above:
        return False
    curr_cols = len(curr_raw.rows[0]) if curr_raw.rows else 0
    if curr_cols != prev_tbl.col_count:
        return False
    # 网格表要求贴底贴顶；三线表审计报表（如资产负债表/利润表）每页末常有留白，允许下方无正文时续接
    min_bottom_ratio = 0.45 if prev_tbl.strategy == "three_line" else 0.70
    if prev_raw.bbox[3] / max(prev_raw.page_height, 1.0) < min_bottom_ratio:
        return False
    return curr_raw.bbox[1] / max(curr_raw.page_height, 1.0) <= 0.22


def merge_into_table(prev_tbl: ParsedTable, curr_raw: RawPageTable, curr_page_no: int) -> None:
    """将跨页续表原位合并进前表对象，并刷新页码范围与 Markdown。"""
    prev_tbl.rows = _merge_continuation_rows(prev_tbl.rows, curr_raw.rows, prev_tbl.headers)
    prev_tbl.page_end = curr_page_no
    prev_tbl.bboxes_by_page[curr_page_no] = curr_raw.bbox
    prev_tbl.is_merged = True
    prev_tbl.markdown = render_table_markdown(prev_tbl.title, prev_tbl.headers, prev_tbl.rows)
