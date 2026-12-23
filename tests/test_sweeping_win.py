from __future__ import annotations

from pathlib import Path

from paper_audit.analyzers.table_forensics import analyze_latex_tables


def _write_tex(tmp_path: Path, body: str) -> Path:
    tex = tmp_path / "t.tex"
    tex.write_text(body, encoding="utf-8")
    return tmp_path


def test_sweeping_marginal_win_detected(tmp_path: Path):
    """目标方法处处赢所有基线、平均只赢约 0.3 个百分点且无一处显著领先 → 应报警。"""
    # 8 个数据集，基线最好值依次 81.x~73.x，Ours 每列只赢 0.20~0.35 个百分点
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8",
        "BaseA & 81.50 & 80.00 & 79.00 & 78.00 & 77.00 & 76.00 & 75.00 & 74.00",
        "BaseB & 81.20 & 79.80 & 78.80 & 77.70 & 76.60 & 75.50 & 74.40 & 73.30",
        "Ours  & \\textbf{81.75} & \\textbf{80.25} & \\textbf{79.25} & \\textbf{78.25} & \\textbf{77.25} & \\textbf{76.20} & \\textbf{75.20} & \\textbf{74.20}",
    ]
    body = (
        "\\begin{table}\n\\caption{Accuracy (\\%) across datasets.}\n"
        "\\begin{tabular}{lcccccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    findings, _, _ = analyze_latex_tables(tmp_path)
    sweep = [f for f in findings if f.category == "sweeping_win"]
    assert sweep, "应当检测出处处险胜"
    f = sweep[0]
    assert f.severity.value in ("HIGH", "MEDIUM")
    assert f.extra["method"] == "Ours"
    assert f.extra["units"] >= 5
    # 平均优势应落在一个百分点以内
    assert f.extra["avg_margin"] <= 0.01


def test_significant_lead_not_flagged(tmp_path: Path):
    """目标方法处处赢但至少一处显著领先（>2pp）→ 正常强势，不应报 sweeping_win。"""
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6",
        "BaseA & 80.00 & 80.00 & 80.00 & 80.00 & 80.00 & 80.00",
        "Ours  & \\textbf{84.00} & \\textbf{82.00} & \\textbf{83.00} & \\textbf{81.00} & \\textbf{85.00} & \\textbf{82.00}",
    ]
    body = (
        "\\begin{table}\n\\caption{Accuracy (\\%).}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    findings, _, _ = analyze_latex_tables(tmp_path)
    assert not any(f.category == "sweeping_win" and f.severity.value in ("HIGH", "MEDIUM") for f in findings)


def test_losing_some_units_not_flagged(tmp_path: Path):
    """目标方法在某些数据集上输给基线 → 真实研究常态，不应报处处险胜。"""
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6",
        "BaseA & 80.00 & 80.00 & 80.00 & 80.00 & 80.00 & 80.00",
        "Ours  & \\textbf{80.20} & \\textbf{80.15} & \\textbf{79.50} & \\textbf{80.25} & \\textbf{79.00} & \\textbf{80.10}",
    ]
    body = (
        "\\begin{table}\n\\caption{Accuracy (\\%).}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    findings, _, _ = analyze_latex_tables(tmp_path)
    assert not any(f.category == "sweeping_win" for f in findings)


def test_insufficient_units_not_flagged(tmp_path: Path):
    """可比单元 < min_units(5) → 不启动检测，避免小表误报。"""
    rows = [
        "Method & D1 & D2",
        "BaseA & 80.00 & 79.00",
        "Ours  & \\textbf{80.20} & \\textbf{79.20}",
    ]
    body = (
        "\\begin{table}\n\\caption{Accuracy (\\%).}\n"
        "\\begin{tabular}{lcc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    findings, _, _ = analyze_latex_tables(tmp_path)
    assert not any(f.category == "sweeping_win" for f in findings)


def test_no_bold_no_self_hint_skipped(tmp_path: Path):
    """既无加粗行也无 Ours/Proposed 命名 → 无法判定自身方法，应跳过（不误报）。"""
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6",
        "M1 & 80.20 & 80.15 & 80.20 & 80.25 & 80.10 & 80.20",
        "M2 & 80.00 & 80.00 & 80.00 & 80.00 & 80.00 & 80.00",
    ]
    body = (
        "\\begin{table}\n\\caption{Accuracy (\\%).}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    findings, _, _ = analyze_latex_tables(tmp_path)
    assert not any(f.category == "sweeping_win" for f in findings)
