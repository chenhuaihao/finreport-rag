"""文档解析、表格结构化与父子切分数据模型（Pydantic v2）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]


class ParsedTable(BaseModel):
    """单张结构化财报表格（支持跨页合并后的完整表示）。"""

    table_id: str = Field(..., description="表格唯一标识，如 byd_2025_ar_p11_t0")
    doc_id: str
    page_start: int = Field(..., ge=1, description="起始原始页码（1-based）")
    page_end: int = Field(..., ge=1, description="结束原始页码（跨页续表时大于起始页）")
    section: str = Field(default="", description="所属年报章节标题")
    title: str = Field(default="", description="紧邻表格上方的表题及计量单位上下文")
    headers: list[str] = Field(default_factory=list, description="展平后的单行表头列名")
    rows: list[list[str]] = Field(default_factory=list, description="清洗后的数据行")
    markdown: str = Field(default="", description="渲染后的完整 Markdown 表格（含表题前缀）")
    bbox: BBox = Field(..., description="起始页上的表格包围盒 (x0, top, x1, bottom)")
    bboxes_by_page: dict[int, BBox] = Field(
        default_factory=dict,
        description="每一原始页上该表格占据的 BBox，用于正文行级去重",
    )
    strategy: Literal["grid", "three_line"] = "grid"
    is_merged: bool = Field(default=False, description="是否经过跨页续表合并")

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def col_count(self) -> int:
        if self.headers:
            return len(self.headers)
        return len(self.rows[0]) if self.rows else 0


class ParsedBlock(BaseModel):
    """页面内按阅读顺序排列的原子内容块（正文段落或结构化表格）。"""

    block_type: Literal["text", "table"]
    text: str
    page_no: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    section: str = ""
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    table: ParsedTable | None = None


class ParsedPage(BaseModel):
    """单页原生 PDF 解析结果（已剔除页眉页脚与表格重复文本）。"""

    doc_id: str
    company: str
    fiscal_year: int
    page_no: int = Field(..., ge=1, description="原始年报页码（支持样张映射还原）")
    section: str = ""
    is_toc: bool = False
    page_width: float = 0.0
    page_height: float = 0.0
    blocks: list[ParsedBlock] = Field(default_factory=list)
    tables: list[ParsedTable] = Field(default_factory=list)
    removed_header_footer_lines: int = 0
    deduped_table_text_lines: int = 0


class ParentChunk(BaseModel):
    """SQLite parent_chunks 存储单元（完整段落上下文或原子保护表格）。"""

    parent_id: str
    doc_id: str
    company: str
    fiscal_year: int
    doc_type: Literal["annual_report", "financial_csv"] = "annual_report"
    page_no: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    section: str = ""
    content_type: Literal["text", "table", "tabular_row"] = "text"
    table_title: str = ""
    content: str
    char_count: int = Field(..., ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    """BM25 与向量检索单元（指向唯一 parent_id 供精排后回溯父块）。"""

    chunk_id: str
    parent_id: str
    strategy: Literal["fixed", "parent_child"]
    doc_id: str
    company: str
    fiscal_year: int
    doc_type: Literal["annual_report", "financial_csv"] = "annual_report"
    page_no: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    section: str = ""
    content_type: Literal["text", "table", "tabular_row"] = "text"
    content: str
    char_count: int = Field(..., ge=0)
