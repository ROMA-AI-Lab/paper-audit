from __future__ import annotations

from pathlib import Path

from paper_audit.analyzers.table_forensics import analyze_latex_tables


def _write_tex(tmp_path: Path, body: str) -> Path:
    tex = tmp_path / "t.tex"
    tex.write_text(body, encoding="utf-8")
    return tmp_path


def _extract_score_manip(tmp_path: Path):
    findings, _, _ = analyze_latex_tables(tmp_path)
    return [f for f in findings if f.category == "score_manipulation"]


def test_avg_manipulation_detected(tmp_path: Path):
    """SAPO 手法：某行 Avg 被手工改写，其他行 Avg 计算正确 → 应报警。"""
    rows = [
        "Method & T1 & T2 & T3 & T4 & T5 & T6 & T7 & Avg",
        "BaseA & 70 & 71 & 69 & 70 & 72 & 68 & 71 & 70.1",      # 均值≈70.1，正确
        "BaseB & 60 & 61 & 59 & 60 & 62 & 58 & 61 & 60.1",      # 均值≈60.1，正确
        "Ours  & 45 & 44 & 46 & 45 & 44 & 45 & 44 & 47.8",      # 均值≈44.7，却写 47.8（+3.1）
    ]
    body = (
        "\\begin{table}\n\\caption{Results.}\n"
        "\\begin{tabular}{lccccccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    hits = _extract_score_manip(tmp_path)
    assert hits, "应检测出 Avg 篡改"
    assert any("平均" in f.title or "Avg" in f.title for f in hits)
    assert any("Ours" in (f.extra.get("row") or "") for f in hits)


def test_integer_offset_detected(tmp_path: Path):
    """DP-Merging 手法：一行 = 另一行减精确 20 → 应报警。"""
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6",
        "Published & 80.0 & 75.0 & 70.0 & 65.0 & 60.0 & 55.0",
        "Ours(DP)  & 60.0 & 55.0 & 50.0 & 45.0 & 40.0 & 35.0",   # = Published - 20
    ]
    body = (
        "\\begin{table}\n\\caption{DP results.}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    hits = _extract_score_manip(tmp_path)
    assert hits, "应检测出整数偏移"
    assert any(f.extra.get("offset") == 20 for f in hits)


def test_decimal_drop_detected(tmp_path: Path):
    """HiKGR 手法：多格精确减 0.1 → 应报警（MEDIUM）。"""
    rows = [
        "Method & M1 & M2 & M3 & M4 & M5 & M6",
        "Published & 0.532 & 0.433 & 0.703 & 0.601 & 0.711 & 0.555",
        "Ours      & 0.432 & 0.333 & 0.603 & 0.501 & 0.611 & 0.455",   # 每个都减 0.1
    ]
    body = (
        "\\begin{table}\n\\caption{KGR results.}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    hits = _extract_score_manip(tmp_path)
    assert hits, "应检测出精确减 0.1"
    assert any(f.extra.get("drop") == 0.1 for f in hits)


def test_normal_avg_not_flagged(tmp_path: Path):
    """正常表格：Avg 计算正确 → 不报警。"""
    rows = [
        "Method & T1 & T2 & T3 & Avg",
        "BaseA & 70 & 71 & 69 & 70.0",
        "BaseB & 60 & 61 & 59 & 60.0",
        "Ours  & 80 & 82 & 81 & 81.0",
    ]
    body = (
        "\\begin{table}\n\\caption{Results.}\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    hits = _extract_score_manip(tmp_path)
    assert not hits, "正常 Avg 不应误报"


def test_no_offset_among_independent_rows(tmp_path: Path):
    """独立实验数据：无精确整数偏移 → 不报警。"""
    rows = [
        "Method & D1 & D2 & D3 & D4 & D5 & D6",
        "BaseA & 81.3 & 74.8 & 79.2 & 66.7 & 71.5 & 88.1",
        "BaseB & 77.1 & 80.9 & 69.4 & 73.2 & 85.6 & 79.8",
    ]
    body = (
        "\\begin{table}\n\\caption{Results.}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + "\n\\\\\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    _write_tex(tmp_path, body)
    hits = _extract_score_manip(tmp_path)
    assert not hits, "独立数据不应误报整数偏移"
