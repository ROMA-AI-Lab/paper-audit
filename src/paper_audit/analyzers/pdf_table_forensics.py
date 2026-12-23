"""纯 PDF 输入下的结果表数值取证。

把 PyMuPDF ``page.find_tables()`` 的输出转成 ``table_forensics.ParsedTable``，
复用 LaTeX 路径已有的 8 类内部一致性检测，使 ``paper-audit check --pdf``
也能自动核查表格算术、P/R/F1 代数闭合、GRIM 离散可行性、末位数字分布、
跨行尾数碰撞/常量偏移等异常。

设计取舍：PDF 提取天然丢失粗体、多行表头语义与 caption 精确边界，
因此本模块的告警统一标注 ``pdf_table_forensics`` 并要求视觉复核；
只有「≥2 数据行 × ≥2 数值列」的表才纳入，避免把附录参数表当结果表。
**不跑跨表一致性检测**：PDF 表头语义不稳，且同一方法在主表/附录不同设置下
数值本就不同，实测在 TRIAGE PDF 上产生 13 条全假 HIGH，会淹没真信号。
"""

from __future__ import annotations

import re
from pathlib import Path

try:  # PyMuPDF >= 1.24 推荐入口
    import pymupdf as fitz
except ImportError:  # pragma: no cover - 老版本兼容
    import fitz

from ..config import ProjectConfig
from ..models import Finding
from .table_forensics import (
    CellNum,
    ParsedTable,
    _check_table_internal,
)

MIN_DATA_ROWS = 2
MIN_NUMERIC_COLS = 2

_AVG_WORD = re.compile(r"\b(avg|mean|average)\b", re.I)
_PURE_AVG = re.compile(r"^(avg|mean|average)\.?$", re.I)


def _sanitize_pdf_header(header: str) -> str:
    """避免把 'Mean / Med ∆' 这类复合指标列误判为算术平均列。

    table_forensics._check_table_internal 用 \\b(avg|mean|average)\\b 找 Avg 列，
    再拿「前面各列」算均值；PDF 表头语义不稳，复合列名命中后会拿计数/百分比列
    去对账一个 3.22 的差值，产生量纲荒谬的假 HIGH（实测 main.pdf p28 共 4 条）。
    只有纯 Avg/Mean/Average 列名才保留关键词，其余改写后再交给检测器。
    """
    h = header.strip()
    if _PURE_AVG.match(h) or not _AVG_WORD.search(h):
        return header
    return _AVG_WORD.sub("Metric", header)

_NUM_HEAD = re.compile(r"^([-+]?\d+(?:\.\d+)?)")
_STD = re.compile(r"(?:±|\+/-)\s*(\d+(?:\.\d+)?)")
_CAP = re.compile(
    r"^\s*(?:Table|TABLE|Tab\.)\s*(\d+|[IVX]+)\s*[:.\-–]\s*(.{3,220})$", re.MULTILINE
)


def _normalize(text: object) -> str:
    s = "" if text is None else str(text)
    return (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
        .strip()
    )


def _clean_text(text: object) -> str:
    return re.sub(r"\s+", " ", _normalize(text)).strip()[:80]


def _parse_pdf_numeric_cell(cell: object) -> CellNum | None:
    """解析 PDF 表格单元格，兼容 71.2±2.6%、0.891 [0.848, 0.927]、1.5×、≈0.94 等写法。"""
    s = _normalize(cell)
    if not s:
        return None
    s = re.sub(r"^[†‡*≈∼~><≥≤\s]+", "", s)
    m = _NUM_HEAD.match(s)
    if not m:
        return None
    raw = m.group(1).lstrip("+")
    std_m = _STD.search(s)
    return CellNum(
        raw=raw,
        value=float(raw),
        decimals=len(raw.split(".")[1]) if "." in raw else 0,
        is_bold=False,
        std=float(std_m.group(1)) if std_m else None,
    )


def _expand_multiline_rows(raw_rows: list[list[object]]) -> list[list[str]]:
    """find_tables 常把一列的多行塞进一个 cell（\\n 分隔），在此按行拆开。"""
    out: list[list[str]] = []
    for row in raw_rows:
        parts = [_normalize(c).split("\n") for c in row]
        n = max((len(p) for p in parts), default=1)
        if n > 1 and all(len(p) == n for p in parts):
            for k in range(n):
                out.append([p[k].strip() for p in parts])
        else:
            out.append([_clean_text(c) for c in row])
    return out


def _build_table(
    raw_rows: list[list[object]], file_rel: str, page_no: int, caption: str, table_idx: int
) -> ParsedTable | None:
    rows = _expand_multiline_rows(raw_rows)
    if not rows:
        return None
    ncols = max(len(r) for r in rows)
    if ncols < MIN_NUMERIC_COLS + 1:
        return None

    headers: list[str] = []
    parsed: list[tuple[str, list[CellNum | None]]] = []
    for row in rows:
        cells = (row + [""] * (ncols - len(row)))[:ncols]
        nums = [_parse_pdf_numeric_cell(c) for c in cells[1:]]
        n_num = sum(1 for x in nums if x is not None)
        if n_num < MIN_NUMERIC_COLS or n_num * 2 < len(nums):
            if not parsed:
                headers = [_clean_text(c) for c in cells]
            continue
        parsed.append((_clean_text(cells[0]), nums))

    if len(parsed) < MIN_DATA_ROWS:
        return None

    if len(headers) != ncols:
        base = headers[:ncols]
        base += [f"Col{i + 1}" for i in range(len(base), ncols)]
        headers = base
    if not headers[0]:
        headers[0] = "Method"
    headers = [_sanitize_pdf_header(h) for h in headers]

    return ParsedTable(
        file_rel=f"{file_rel}:t{table_idx}",
        line_no=page_no,
        caption=f"PDF Table {table_idx} @ p{page_no}: {caption}"[:260],
        headers=headers,
        rows=parsed,
    )


def _page_captions(page: object) -> list[str]:
    try:
        text = page.get_text()  # type: ignore[attr-defined]
    except Exception:
        return []
    return [_clean_text(m.group(2)) for m in _CAP.finditer(text or "")]


def analyze_pdf_tables(
    workspace: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], int]:
    """扫描目录下所有 PDF 的结果表，返回（告警列表, 数值表数量）。"""
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    tables_cnt = 0
    pdfs = sorted(
        p for p in workspace.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(workspace)))
    )
    all_tables: list[ParsedTable] = []

    for pdf_path in pdfs:
        rel = str(pdf_path.relative_to(workspace))
        try:
            doc = fitz.open(pdf_path)
        except Exception:
            continue
        with doc:
            for page_no, page in enumerate(doc, start=1):
                try:
                    found = page.find_tables()
                except Exception:
                    continue
                captions = _page_captions(page)
                for idx, tab in enumerate(found.tables, start=1):
                    try:
                        raw_rows = tab.extract()
                    except Exception:
                        continue
                    caption = captions[min(idx - 1, len(captions) - 1)] if captions else f"Table @{page_no}"
                    tb = _build_table(raw_rows, rel, page_no, caption, idx)
                    if tb is None:
                        continue
                    tables_cnt += 1
                    all_tables.append(tb)
                    findings.extend(_check_table_internal(tb, cfg))

    # 跨表聚合检测（复用 LaTeX 路径的险胜 + 分数操纵检测器）
    # 注意：PDF find_tables 无粗体语义，is_bold 恒为 False，故 sweeping_win 的
    # 「加粗行识别自身方法」会失效、只能靠 SELF_HINTS 名字匹配；score_manipulation
    # 的 Avg 篡改/整数偏移/精确减 0.1 检测不依赖粗体，可直接复用。
    from .score_manipulation import detect_score_manipulation

    findings.extend(detect_score_manipulation(all_tables, cfg))

    tagged: list[Finding] = []
    for f in findings:
        # 统一打 pdf_table_forensics 类别（保持本 analyzer 的类别契约），
        # 具体检测器身份记在 extra["detector"]，供评测归类。
        detector = f.category
        f.category = "pdf_table_forensics"
        f.evidence = "[PDF find_tables 自动提取，需视觉复核] " + f.evidence
        f.extra = {**f.extra, "source": "pdf_find_tables", "detector": detector}
        tagged.append(f)
    return tagged, tables_cnt
