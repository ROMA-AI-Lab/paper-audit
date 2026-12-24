"""源论文真值对表（baseline 数值 vs 用户提供的源论文真值）。

背景（2026-12-24 定方向）：真值索引 baselines.json 之前只对孙教授个人有效
（私有路径 + 人工录入），对他人/通用场景会「诚实空转」。更实用的通用流程是两段式：

1. **第一轮评估后提示**：从主论文表格识别出 baseline 方法名，输出「待提供源论文
   清单」，提示用户把这些 baseline 的源论文 PDF 放进来；
2. **用户提供源论文后对表**：从源论文 PDF 抽表格数值作为真值，与主论文报告的
   baseline 数值逐格对表，报「只降不升」（ETH 实锤 HiKGR 的手法）等信号。

本模块复用 pdf_table_forensics 的表格构建与 truth_fetcher 的对表逻辑，零新依赖。
"""

from __future__ import annotations

import re
from pathlib import Path

from ..config import ProjectConfig
from ..models import Finding, Severity
from .table_forensics import ParsedTable
from .truth_fetcher import _norm, compare_baseline_against_truth

# 纯指标/统计行，不当作 baseline 方法名
_INDICATOR_ROW = re.compile(
    r"^(avg|mean|average|wins|ties|losses?|rank|total|sum|std|p\s*-?value|f\s*-?value)$",
    re.I,
)


def extract_tables_from_pdf_dir(pdf_dir: Path, cfg: ProjectConfig) -> list[ParsedTable]:
    """从目录下所有 PDF 提取结果表（复用 pdf_table_forensics 的构建逻辑）。"""
    import pymupdf as fitz

    from .pdf_table_forensics import _build_table, _page_captions

    tables: list[ParsedTable] = []
    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )
    for pdf_path in pdfs:
        rel = str(pdf_path.relative_to(pdf_dir))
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
                    if tb is not None:
                        tables.append(tb)
    return tables


def identify_baselines(tables: list[ParsedTable]) -> list[str]:
    """从主论文表格行名识别 baseline 方法名（排除本文方法 / 表头 / 纯指标行）。"""
    from .sweeping_win import _is_self_row

    names: list[str] = []
    seen: set[str] = set()
    for tb in tables:
        for row_name, _cells in tb.rows:
            r = (row_name or "").strip()
            if not r or _is_self_row(r):
                continue
            if _INDICATOR_ROW.match(r) or len(r) > 40:
                continue
            k = _norm(r)
            if k and k not in seen:
                seen.add(k)
                names.append(r)
    return names


def _reported_values(main_tables: list[ParsedTable], name: str) -> list[float] | None:
    """从主论文表格里取某 baseline 行的报告数值。"""
    target = _norm(name)
    for tb in main_tables:
        for row_name, cells in tb.rows:
            if _norm((row_name or "").strip()) != target:
                continue
            vals = [
                float(c.value)
                for c in cells
                if c is not None and getattr(c, "value", None) is not None
            ]
            if len(vals) >= 2:
                return vals
    return None


def _match_source_row(source_tables: list[ParsedTable], name: str) -> tuple[str, list[float]] | None:
    """在源论文表格里匹配 baseline 名，返回 (来源, 真值数值列表)。"""
    target = _norm(name)
    exact: tuple[str, list[float]] | None = None
    for tb in source_tables:
        for row_name, cells in tb.rows:
            rn = (row_name or "").strip()
            rk = _norm(rn)
            if not rk:
                continue
            vals = [
                float(c.value)
                for c in cells
                if c is not None and getattr(c, "value", None) is not None
            ]
            if len(vals) < 2:
                continue
            if rk == target:
                return (f"{tb.file_rel}::{rn}", vals)
            # 子串匹配（target 足够长才启用，避免过短误配）
            if exact is None and len(target) >= 4 and target in rk:
                exact = (f"{tb.file_rel}::{rn}", vals)
    return exact


def suggest_source_papers(main_tables: list[ParsedTable]) -> Finding | None:
    """生成「待提供源论文清单」INFO 提示，引导用户做第二段对表。"""
    baselines = identify_baselines(main_tables)
    if not baselines:
        return None
    return Finding(
        category="truth_discrepancy",
        severity=Severity.INFO,
        title=f"识别到 {len(baselines)} 个 baseline，可提供源论文做「压基线」对表",
        location="source_paper_truth",
        evidence=(
            f"主论文对比的 baseline 方法：{', '.join(baselines[:20])}"
            f"{'…' if len(baselines) > 20 else ''}。"
        ),
        suggestion=(
            "如需检测「相对已发表真值只降不升」的压基线手法，请把这些 baseline 的"
            "源论文 PDF 放入同一目录，并以 --source-papers <dir> 重新运行对表。"
        ),
        extra={"baselines": baselines},
    )


def compare_against_source_papers(
    main_tables: list[ParsedTable],
    source_pdf_dir: Path | str | None,
    cfg: ProjectConfig | None = None,
) -> tuple[list[Finding], list[str], int]:
    """主论文 baseline 数值 vs 用户提供的源论文真值逐格对表。

    返回 (findings, missing_baselines, compared_count)：
    - findings：只降不升（HIGH）或大面积不一致（MEDIUM）的告警；
    - missing_baselines：已识别但源论文未提供 / 未匹配到真值的 baseline 清单；
    - compared_count：成功对表的 baseline 数。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    if not source_pdf_dir:
        return findings, [], 0
    sp = Path(source_pdf_dir).expanduser()
    if not sp.exists() or not sp.is_dir():
        return findings, [], 0

    source_tables = extract_tables_from_pdf_dir(sp, cfg)
    if not source_tables:
        return findings, identify_baselines(main_tables), 0

    baselines = identify_baselines(main_tables)
    missing: list[str] = []
    compared = 0

    for name in baselines:
        reported = _reported_values(main_tables, name)
        if not reported:
            missing.append(name)
            continue
        match = _match_source_row(source_tables, name)
        if match is None:
            missing.append(name)
            continue
        source_loc, truth_vals = match
        cmp = compare_baseline_against_truth(name, reported, truth_vals)
        if cmp.get("status") != "compared":
            continue
        compared += 1
        total = int(cmp.get("total", 0))
        matches = int(cmp.get("matches", 0))
        lowered = int(cmp.get("lowered", 0))
        raised = int(cmp.get("raised", 0))

        if cmp.get("only_lowered"):
            findings.append(
                Finding(
                    category="truth_discrepancy",
                    severity=Severity.HIGH,
                    title=f"baseline `{name}` 相对源论文真值「只降不升」（疑似人为压基线）",
                    location=source_loc,
                    evidence=(
                        f"{total} 格中 {matches} 格吻合、{lowered} 格偏低、{raised} 格偏高，"
                        f"最大降幅 {cmp.get('max_lower')}，无任何升高——"
                        f"与 ETH 实锤的 HiKGR「13 格只降不升」手法一致。"
                    ),
                    suggestion="核对源论文真值，确认主论文是否逐格下调该 baseline 以制造优势。",
                    extra={"method": name, "cmp": cmp, "source": source_loc},
                )
            )
        elif total >= 3 and matches / total < 0.5:
            findings.append(
                Finding(
                    category="truth_discrepancy",
                    severity=Severity.MEDIUM,
                    title=f"baseline `{name}` 报告值与源论文真值大面积不一致",
                    location=source_loc,
                    evidence=(
                        f"{total} 格中仅 {matches} 格吻合（{matches / total:.0%}），"
                        f"{lowered} 格偏低、{raised} 格偏高，最大降幅 {cmp.get('max_lower')}、"
                        f"最大升幅 {cmp.get('max_raise')}。"
                    ),
                    suggestion="核对是否为不同数据集/实验设置导致，或主论文抄录错误。",
                    extra={"method": name, "cmp": cmp, "source": source_loc},
                )
            )

    return findings, missing, compared
