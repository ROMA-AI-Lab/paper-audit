"""v0.4.1 纯位图表格视觉兜底回归测试。"""

from __future__ import annotations

import re


def _make_pdf(path, lines, fontsize: int = 11) -> None:
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page()
    # 用 insert_textbox 自动换行，避免 insert_text 对超长行截断
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), "\n".join(lines), fontsize=fontsize)
    doc.save(str(path))
    doc.close()


def test_has_table_caption_regex():
    from src.paper_audit.analyzers.visual_table_fallback import _has_table_caption

    assert _has_table_caption("TABLE I: Details of the Datasets")
    assert _has_table_caption("Table 2 shows results.")
    assert _has_table_caption("Tab. 3: ablation")
    assert not _has_table_caption("Figure 1: overview")
    assert not _has_table_caption("no caption here")


def test_digit_density():
    from src.paper_audit.analyzers.visual_table_fallback import _digit_density

    n, r = _digit_density("12 34 56 78 90")
    assert n == 10
    assert abs(r - 10 / 14) < 1e-9  # 10 数字 / 14 字符
    n2, r2 = _digit_density("")
    assert n2 == 0 and r2 == 0.0


def test_render_flags_caption_without_table(tmp_path):
    from src.paper_audit.analyzers.visual_table_fallback import render_bitmap_table_pages

    _make_pdf(tmp_path / "a.pdf", ["Table 1: Comparison of Methods"])
    findings, exported, cnt = render_bitmap_table_pages(
        tmp_path, tmp_path / "vf", export_prefix="vf"
    )
    assert cnt == 1
    assert len(exported) == 1
    assert exported[0] == "vf/a_p001_table.png"
    assert (tmp_path / exported[0]).exists()
    assert findings and findings[0].severity.value == "INFO"
    assert "位图" in findings[0].title


def test_render_flags_dense_digits_without_table(tmp_path):
    from src.paper_audit.analyzers.visual_table_fallback import render_bitmap_table_pages

    # 一页纯数字（无表格标题），数字密度高 → 数字密度规则命中
    line = " ".join(str(i) for i in range(100))
    _make_pdf(tmp_path / "b.pdf", [line])
    findings, exported, cnt = render_bitmap_table_pages(
        tmp_path, tmp_path / "vf", export_prefix="vf"
    )
    assert cnt >= 1
    assert exported


def test_max_pages_cap(tmp_path):
    from src.paper_audit.analyzers.visual_table_fallback import render_bitmap_table_pages

    # 构造 3 页各有标题的 PDF，设上限 2 → 只渲染 2 页
    lines = ["Table 1: a", "Table 2: b", "Table 3: c"]
    import pymupdf as fitz

    doc = fitz.open()
    for _ in range(3):
        page = doc.new_page()
        page.insert_text((72, 72), "Table 9: placeholder", fontsize=11)
    doc.save(str(tmp_path / "c.pdf"))
    doc.close()

    findings, exported, cnt = render_bitmap_table_pages(
        tmp_path, tmp_path / "vf", max_pages=2, export_prefix="vf"
    )
    assert cnt == 2
    assert len(exported) == 2
