"""第 1 周语料准备工具：
1. 从巨潮资讯网下载（或从本地目录复制）3 家目标公司 2025 年报 PDF 至 data/raw/；
2. 校验 PDF 文件头、原生文本层、总页数与 SHA-256，并原地回填 data/MANIFEST.md；
3. 自动定位主要财务指标/分部营收/研发投入/合并报表页（或按指定页码），截取 20~30 页样张至 data/sample/。

仅使用 Python 标准库 + 第 1 周已安装的 pymupdf (fitz)。仅限个人学习与非商业技术研究。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

TARGETS: list[tuple[str, str, str, str]] = [
    ("002594", "002594.SZ", "比亚迪", "byd"),
    ("300760", "300760.SZ", "迈瑞医疗", "mindray"),
    ("300124", "300124.SZ", "汇川技术", "inovance"),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
}

EXCLUDE_KEYWORDS = (
    "摘要", "英文", "更正", "补充", "取消", "半年度", "季度",
    "社会责任", "可持续发展", "ESG", "审计", "提示性", "修订说明",
)

# 自动截取样张时优先定位的核心财务与跨页表格段落：(关键词, 连续截取页数)
SAMPLE_ANCHORS: list[tuple[str, int]] = [
    ("主要会计数据和财务指标", 5),
    ("营业收入构成", 5),
    ("研发投入", 4),
    ("合并资产负债表", 6),
    ("合并利润表", 4),
]


@dataclass
class ReportRecord:
    doc_id: str
    code_full: str
    company: str
    slug: str
    fiscal_year: str
    title: str
    rel_path: str
    page_count: str
    native_ok: str
    sha256: str
    source_url: str
    download_date: str


def post_json(url: str, form_data: dict[str, str]) -> dict | list:
    encoded = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(url, data=encoded, headers=HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_org_id(stock_code: str) -> str:
    data = post_json(
        "https://www.cninfo.com.cn/new/information/topSearch/query",
        {"keyWord": stock_code},
    )
    for item in data:
        if item.get("code") == stock_code and item.get("orgId"):
            return str(item["orgId"])
    raise RuntimeError(f"未在巨潮资讯网查到 {stock_code} 对应的 orgId")


def find_annual_report(stock_code: str, org_id: str, target_year: str) -> dict:
    payload = {
        "stock": f"{stock_code},{org_id}",
        "tabName": "fulltext",
        "pageSize": "30",
        "pageNum": "1",
        "column": "szse",
        "category": "category_ndbg_szsh",
        "plate": "sz",
        "seDate": f"{target_year}-01-01~{int(target_year) + 1}-12-31",
        "isHLtitle": "false",
    }
    res = post_json("https://www.cninfo.com.cn/new/hisAnnouncement/query", payload)
    candidates: list[tuple[int, int, dict]] = []
    for ann in res.get("announcements") or []:
        title = str(ann.get("announcementTitle", "")).strip()
        if f"{target_year}年年度报告" not in title:
            continue
        if any(bad in title for bad in EXCLUDE_KEYWORDS):
            continue
        is_updated = 1 if "更新" in title else 0
        candidates.append((is_updated, int(ann.get("announcementTime", 0)), ann))

    if not candidates:
        raise RuntimeError(f"{stock_code} 未匹配到 {target_year} 年完整年度报告")
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=HEADERS, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_pdf(path: Path) -> tuple[str, str]:
    """校验 PDF 文件头、页数及是否为原生数字文本版。"""
    with path.open("rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError(f"{path.name} 文件头异常，不是有效 PDF")
    try:
        import fitz  # type: ignore

        with fitz.open(path) as doc:
            sample_idx = [p for p in (0, 5, 10, 20) if p < len(doc)]
            chars = sum(len(doc[p].get_text("text").strip()) for p in sample_idx)
            status = "[x] 通过" if chars > 300 else "[!] 疑似扫描版"
            return str(len(doc)), status
    except ImportError:
        return "<待装fitz>", "[ ] 待验"


def parse_page_ranges(spec: str, total_pages: int) -> list[int]:
    """将 1-based 页码表达式（如 '1-2,8-18,100-108'）转为去重升序 0-based 索引。"""
    indices: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start < 1 or end < start or end > total_pages:
                raise ValueError(f"页码范围越界：{token}（总页数 {total_pages}）")
            indices.update(range(start - 1, end))
        else:
            p = int(token)
            if p < 1 or p > total_pages:
                raise ValueError(f"页码越界：{p}（总页数 {total_pages}）")
            indices.add(p - 1)
    return sorted(indices)


def auto_select_sample_pages(pdf_path: Path, target_pages: int = 25) -> list[int]:
    """跳过前 5 页目录，自动定位核心财务与跨页附表页面，拼出约 25 页调试样张。"""
    import fitz  # type: ignore

    selected: set[int] = {0}  # 保留封面页便于核对文档身份
    with fitz.open(pdf_path) as doc:
        total = len(doc)
        # 预抽正文并排除含大量目录省略号（....）的目录页
        page_texts = [doc[i].get_text("text") for i in range(total)]
        for keyword, span in SAMPLE_ANCHORS:
            for idx in range(min(5, total), total):
                text = page_texts[idx]
                if keyword in text and text.count("....") < 5:
                    for offset in range(span):
                        if idx + offset < total:
                            selected.add(idx + offset)
                    break

        # 若命中页数不足 20 页，从第 8 页起顺序补足，确保足够覆盖表格
        cursor = min(7, total - 1)
        while len(selected) < min(target_pages, total) and cursor < total:
            selected.add(cursor)
            cursor += 1

    # 控制在最多 30 页以内，符合第 1 周样张规格
    return sorted(selected)[:30]


def compress_page_ranges(zero_based_pages: list[int]) -> str:
    """将 0-based 页码列表格式化为易读的 1-based 区间字符串（如 'P.1, P.8-12'）。"""
    if not zero_based_pages:
        return ""
    pages = [p + 1 for p in sorted(zero_based_pages)]
    ranges: list[str] = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"P.{start}" if start == prev else f"P.{start}-{prev}")
            start = prev = p
    ranges.append(f"P.{start}" if start == prev else f"P.{start}-{prev}")
    return ", ".join(ranges)


def extract_sample_pdf(
    src_pdf: Path, out_pdf: Path, pages_spec: str | None
) -> tuple[int, str, Path]:
    """从原始年报抽取样张 PDF，并输出原始页码映射 JSON 供解析校验对照。"""
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError("截取样张需要 PyMuPDF，请先在 .venv 中安装 requirements.txt") from exc

    with fitz.open(src_pdf) as src_doc:
        indices = (
            parse_page_ranges(pages_spec, len(src_doc))
            if pages_spec
            else auto_select_sample_pages(src_pdf)
        )
        out_doc = fitz.open()
        for idx in indices:
            out_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        out_doc.save(out_pdf, deflate=True)
        out_doc.close()

    # 记录样张页号 -> 原始年报页号映射，调试页码溯源时直接对照
    map_path = out_pdf.with_suffix(".pages.json")
    mapping = {
        "source_pdf": src_pdf.name,
        "sample_pdf": out_pdf.name,
        "sample_page_count": len(indices),
        "original_pages_1based": [i + 1 for i in indices],
    }
    map_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(indices), compress_page_ranges(indices), map_path


def update_manifest(
    manifest_path: Path, records: list[ReportRecord], sample_note: str | None
) -> None:
    """原地更新 data/MANIFEST.md 中对应的 PDF 行与样张说明，保留其他章节不动。"""
    if not manifest_path.exists():
        print(f"[提示] 未找到 {manifest_path}，跳过原地回填。")
        return

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    record_map = {r.doc_id: r for r in records}
    updated_lines: list[str] = []

    for line in lines:
        replaced = False
        for doc_id, r in record_map.items():
            if line.startswith(f"| `{doc_id}`"):
                updated_lines.append(
                    f"| `{r.doc_id}` | {r.company} | {r.code_full} | `{r.fiscal_year}` | "
                    f"{r.title} | `{r.rel_path}` | {r.page_count} | {r.native_ok} | "
                    f"`{r.sha256}` | {r.source_url} | {r.download_date} |"
                )
                replaced = True
                break
        if replaced:
            continue
        if sample_note and line.startswith("- 样张来源："):
            updated_lines.append(f"- 样张来源：{sample_note}")
        else:
            updated_lines.append(line)

    manifest_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    print(f"[已回填] {manifest_path}")


def collect_reports(
    raw_dir: Path, year: str, from_dir: Path | None, force: bool
) -> list[ReportRecord]:
    records: list[ReportRecord] = []
    today = datetime.now().strftime("%Y-%m-%d")
    local_pdfs = (
        sorted(from_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
        if from_dir
        else []
    )

    for code, code_full, company, slug in TARGETS:
        doc_id = f"{slug}_{year}_ar"
        filename = f"{doc_id}.pdf"
        dest = raw_dir / filename

        if from_dir:
            matched = next(
                (p for p in local_pdfs if company in p.name or code in p.name or slug in p.name.lower()),
                None,
            )
            if not matched:
                print(f"[跳过] 在 {from_dir} 未找到「{company} / {code}」PDF")
                continue
            shutil.copy2(matched, dest)
            title, source_url = matched.stem, "手动下载自巨潮资讯网（请补链接）"
        else:
            print(f"[{company} {code_full}] 查询 {year} 年完整年报...")
            org_id = query_org_id(code)
            ann = find_annual_report(code, org_id, year)
            title = str(ann["announcementTitle"]).strip()
            source_url = f"https://static.cninfo.com.cn/{str(ann['adjunctUrl']).lstrip('/')}"
            if dest.exists() and dest.stat().st_size > 100_000 and not force:
                print(f"  已存在，跳过下载：{dest.name}")
            else:
                print(f"  下载中：{title}")
                download_file(source_url, dest)
                time.sleep(1.5)

        pages, native_ok = inspect_pdf(dest)
        sha256 = compute_sha256(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  就绪：{dest.name} | {size_mb:.2f} MB | {pages} 页 | {native_ok} | SHA256={sha256[:12]}")
        records.append(
            ReportRecord(
                doc_id=doc_id,
                code_full=code_full,
                company=company,
                slug=slug,
                fiscal_year=year,
                title=title,
                rel_path=f"data/raw/{filename}",
                page_count=pages,
                native_ok=native_ok,
                sha256=sha256,
                source_url=source_url,
                download_date=today,
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取/归档 2025 年报 PDF、回填 MANIFEST 并截取调试样张")
    parser.add_argument("--year", default="2025", help="目标年报财年（默认 2025）")
    parser.add_argument("--from-dir", type=Path, default=None, help="兜底：从本地下载目录复制 PDF")
    parser.add_argument("--force", action="store_true", help="强制覆盖重下")
    parser.add_argument("--only-sample", action="store_true", help="跳过下载，直接基于现有 PDF 截取样张")
    parser.add_argument("--make-sample", action="store_true", help="同时生成 20~30 页调试样张 PDF")
    parser.add_argument("--sample-company", choices=["byd", "mindray", "inovance"], default="byd")
    parser.add_argument("--sample-pages", default=None, help="自定义 1-based 页码，如 '1,10-18,40-46,110-118'")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = repo_root / "data" / "raw"
    sample_dir = repo_root / "data" / "sample"
    manifest_path = repo_root / "data" / "MANIFEST.md"
    raw_dir.mkdir(parents=True, exist_ok=True)

    records: list[ReportRecord] = []
    if not args.only_sample:
        records = collect_reports(raw_dir, args.year, args.from_dir, args.force)

    sample_note: str | None = None
    if args.make_sample or args.only_sample:
        src_pdf = raw_dir / f"{args.sample_company}_{args.year}_ar.pdf"
        if not src_pdf.exists():
            raise FileNotFoundError(f"未找到原始年报：{src_pdf}")
        out_pdf = sample_dir / f"{args.sample_company}_{args.year}_sample.pdf"
        count, range_desc, map_path = extract_sample_pdf(src_pdf, out_pdf, args.sample_pages)
        sample_note = f"`{src_pdf.name}` 抽取 {count} 页（原始页码：{range_desc}）-> `data/sample/{out_pdf.name}`"
        print(f"\n[样张已生成] {out_pdf}（共 {count} 页：{range_desc}）")
        print(f"[页码映射表] {map_path}")

    if records or sample_note:
        update_manifest(manifest_path, records, sample_note)


if __name__ == "__main__":
    main()