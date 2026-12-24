"""v0.4.0 新特性回归测试：位图曲线重建（理想函数检测）+ 源论文真值对表。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from paper_audit.analyzers.bitmap_plot_reconstruction import _fit_and_r2
from paper_audit.analyzers.source_paper_truth import (
    identify_baselines,
    suggest_source_papers,
)
from paper_audit.analyzers.table_forensics import CellNum, ParsedTable
from paper_audit.models import Severity


def _mk_table(rows: list[tuple[str, list[float]]]) -> ParsedTable:
    parsed = [
        (name, [CellNum(raw=str(v), value=v, decimals=3, is_bold=False) for v in vals])
        for name, vals in rows
    ]
    return ParsedTable(
        file_rel="main.tex",
        line_no=1,
        caption="Table 1",
        headers=["Method", "A", "B", "C", "D"],
        rows=parsed,
    )


# ── 1. 理想函数拟合判定 ──────────────────────────────────────────────────────

def test_fit_and_r2_ideal_sigmoid_detected():
    x = np.linspace(0, 1, 200)
    y = 1.0 / (1 + np.exp(-10 * (x - 0.5)))
    fit = _fit_and_r2(x, y)
    assert fit["model"] == "sigmoid"
    assert fit["r2"] > 0.9999


def test_fit_and_r2_noisy_curve_not_ideal():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 200)
    y = 1.0 / (1 + np.exp(-10 * (x - 0.5))) + rng.normal(0, 0.05, x.size)
    fit = _fit_and_r2(x, y)
    assert fit["r2"] < 0.9995


def test_fit_and_r2_random_scatter_low_r2():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 200)
    fit = _fit_and_r2(x, rng.random(x.size))
    assert fit["r2"] < 0.5


# ── 2. baseline 识别 ─────────────────────────────────────────────────────────

def test_identify_baselines_excludes_self_and_indicator():
    main = _mk_table(
        [
            ("Ours", [0.95, 0.93, 0.91, 0.90]),
            ("Proposed (this work)", [0.94, 0.92, 0.90, 0.89]),
            ("ReAct", [0.60, 0.55, 0.50, 0.45]),
            ("GedGNN", [0.70, 0.68, 0.66, 0.64]),
            ("Avg", [0.75, 0.72, 0.70, 0.68]),
        ]
    )
    names = identify_baselines([main])
    assert "ReAct" in names and "GedGNN" in names
    # 本文方法 / 纯指标行必须被排除
    assert not any("ours" in n.lower() or "this work" in n.lower() for n in names)
    assert "Avg" not in names


def test_suggest_source_papers_lists_baselines():
    main = _mk_table([("Ours", [0.95, 0.93]), ("ReAct", [0.60, 0.55])])
    f = suggest_source_papers([main])
    assert f is not None
    assert f.severity == Severity.INFO
    assert "ReAct" in f.extra["baselines"]


# ── 3. 源论文真值对表（只降不升检测） ─────────────────────────────────────────

def test_compare_against_source_papers_only_lowered(monkeypatch):
    import paper_audit.analyzers.source_paper_truth as spt

    main = _mk_table(
        [
            ("Ours", [0.95, 0.93, 0.91, 0.90]),
            ("ReAct", [0.60, 0.55, 0.50, 0.45]),   # 报告值被整体压低
            ("GedGNN", [0.70, 0.68, 0.66, 0.64]),  # 与真值一致
        ]
    )
    src = _mk_table(
        [
            ("ReAct", [0.80, 0.78, 0.76, 0.74]),   # 真值
            ("GedGNN", [0.70, 0.68, 0.66, 0.64]),  # 真值
        ]
    )

    def fake_extract(pdf_dir, cfg):
        return [src]

    monkeypatch.setattr(spt, "extract_tables_from_pdf_dir", fake_extract)

    # 传入一个存在的目录（真值提取已被 monkeypatch，无需真实 PDF）
    findings, missing, compared = spt.compare_against_source_papers(
        [main], str(Path(__file__).resolve().parent), cfg=None
    )
    assert compared == 2
    # ReAct 只降不升 → HIGH
    highs = [f for f in findings if f.severity == Severity.HIGH]
    assert any("ReAct" in f.title and "只降不升" in f.title for f in highs)
    # GedGNN 一致 → 不报
    assert not any("GedGNN" in f.title for f in findings)


def test_compare_against_source_papers_missing_reported(monkeypatch):
    import paper_audit.analyzers.source_paper_truth as spt

    main = _mk_table([("ReAct", [0.60, 0.55, 0.50, 0.45]), ("HiKGR", [0.72, 0.70])])
    src = _mk_table([("ReAct", [0.80, 0.78, 0.76, 0.74])])  # 无 HiKGR

    monkeypatch.setattr(
        spt, "extract_tables_from_pdf_dir", lambda pdf_dir, cfg: [src]
    )
    findings, missing, compared = spt.compare_against_source_papers(
        [main], str(Path(__file__).resolve().parent), cfg=None
    )
    # HiKGR 未在源论文匹配到真值 → 进 missing
    assert "HiKGR" in missing
    assert compared == 1
