from __future__ import annotations

import html

from .models import AuditSummary, Severity

ICON = {
    Severity.HIGH: "🔴",
    Severity.MEDIUM: "🟡",
    Severity.LOW: "🟠",
    Severity.INFO: "🟢",
}


def render_markdown(summary: AuditSummary, role: str = "advisor") -> str:
    title = (
        "# 📋 论文投稿前诚信与一致性体检报告（导师审阅版）"
        if role == "advisor"
        else "# ✅ 论文投稿前自检报告（学生自测版）"
    )
    highs = [f for f in summary.findings if f.severity == Severity.HIGH]
    meds = [f for f in summary.findings if f.severity == Severity.MEDIUM]
    lows = [f for f in summary.findings if f.severity in (Severity.LOW, Severity.INFO)]

    lines = [
        title,
        "",
        "## 一、扫描总览",
        f"- **Overleaf / 论文源**: `{summary.overleaf_source or '未提供'}`",
        f"- **GitHub / 代码源**: `{summary.github_source or '未提供'}`",
        (
            f"- **覆盖范围**: `.tex` {summary.tex_files} 个 | 矢量 `.pdf` {summary.pdf_files} 个 | "
            f"位图 {len(summary.image_files)} 张 | `.xlsx` {summary.excel_files} 个 | "
            f"LaTeX 表格 {summary.tables_checked} 张 | 参考文献 {summary.bib_entries_checked} 篇 | "
            f"Python 文件 {summary.py_files_checked} 个"
        ),
        f"- **风险汇总**: 🔴 高危 `{len(highs)}` 项 | 🟡 待核实 `{len(meds)}` 项 | 🟠/🟢 提示 `{len(lows)}` 项",
        "",
    ]

    def _emit_section(heading: str, items: list) -> None:
        lines.append(f"## {heading}")
        if not items:
            lines.append("- 无异常。")
            lines.append("")
            return
        for idx, f in enumerate(items, start=1):
            lines.append(f"{idx}. **{ICON[f.severity]} [{f.category}] {f.title}**")
            lines.append(f"   - **位置**: `{f.location}`")
            lines.append(f"   - **证据**: {f.evidence}")
            lines.append(f"   - **建议**: {f.suggestion}")
        lines.append("")

    _emit_section("二、高危红灯（必须核查/修正）", highs)
    _emit_section("三、疑似异常（建议当面核实或视觉复核）", meds)
    _emit_section("四、低风险提示", lows)

    if summary.ipynb_digests:
        lines.append("## 五、仓库 Notebook 残余指标摘要（供人工/Agent 对账）")
        for d in summary.ipynb_digests:
            lines.append(f"- **`{d['file']}`**:")
            for sample in d["sample_metrics"][:6]:
                lines.append(f"  - `{sample}`")
        lines.append("")

    return "\n".join(lines)


def render_html(summary: AuditSummary, role: str = "advisor") -> str:
    """生成干净、简约白底风格的可打印单文件 HTML 体检报告。"""
    title = (
        "论文投稿前诚信与一致性体检报告（导师审阅版）"
        if role == "advisor"
        else "论文投稿前自检报告（学生自测版）"
    )
    highs = [f for f in summary.findings if f.severity == Severity.HIGH]
    meds = [f for f in summary.findings if f.severity == Severity.MEDIUM]
    lows = [f for f in summary.findings if f.severity in (Severity.LOW, Severity.INFO)]

    def _cards(items: list, badge_cls: str) -> str:
        if not items:
            return '<p class="empty">无异常。</p>'
        parts = []
        for f in items:
            parts.append(
                f"""<div class="card {badge_cls}">
  <div class="card-head">
    <span class="badge {badge_cls}">{html.escape(f.severity.value)} · {html.escape(f.category)}</span>
    <strong>{html.escape(f.title)}</strong>
  </div>
  <div class="meta"><b>位置：</b><code>{html.escape(f.location)}</code></div>
  <div class="meta"><b>证据：</b>{html.escape(f.evidence)}</div>
  <div class="meta"><b>建议：</b>{html.escape(f.suggestion)}</div>
</div>"""
            )
        return "\n".join(parts)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #fff; color: #1f2937; max-width: 920px; margin: 32px auto; padding: 0 20px; line-height: 1.6; }}
  h1 {{ font-size: 22px; border-bottom: 2px solid #111827; padding-bottom: 10px; }}
  h2 {{ font-size: 16px; margin-top: 28px; color: #111827; }}
  .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }}
  .stat-box {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 12px 16px; }}
  .stat-num {{ font-size: 24px; font-weight: 700; }}
  .high-num {{ color: #b91c1c; }} .med-num {{ color: #b45309; }} .low-num {{ color: #374151; }}
  .card {{ border: 1px solid #e5e7eb; border-left: 4px solid #9ca3af; border-radius: 6px; padding: 12px 16px; margin-bottom: 12px; }}
  .card.high {{ border-left-color: #dc2626; }} .card.med {{ border-left-color: #d97706; }} .card.low {{ border-left-color: #6b7280; }}
  .badge {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; margin-right: 8px; background: #f3f4f6; }}
  .badge.high {{ background: #fee2e2; color: #991b1b; }} .badge.med {{ background: #fef3c7; color: #92400e; }}
  .meta {{ font-size: 14px; margin-top: 4px; color: #374151; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 3px; font-size: 13px; }}
  .empty {{ color: #6b7280; font-size: 14px; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="meta"><b>Overleaf / 论文源：</b><code>{html.escape(summary.overleaf_source or "未提供")}</code><br/>
  <b>GitHub / 代码源：</b><code>{html.escape(summary.github_source or "未提供")}</code><br/>
  <b>扫描统计：</b>.tex {summary.tex_files} | 矢量 .pdf {summary.pdf_files} | 位图 {len(summary.image_files)} | .xlsx {summary.excel_files} | 表格 {summary.tables_checked} | 文献 {summary.bib_entries_checked} | .py {summary.py_files_checked}</p>
  <div class="stats">
    <div class="stat-box"><div class="stat-num high-num">{len(highs)}</div><div>高危红灯 (HIGH)</div></div>
    <div class="stat-box"><div class="stat-num med-num">{len(meds)}</div><div>待核实项 (MEDIUM)</div></div>
    <div class="stat-box"><div class="stat-num low-num">{len(lows)}</div><div>低风险提示 (LOW/INFO)</div></div>
  </div>
  <h2>一、高危红灯（必须核查/修正）</h2>
  {_cards(highs, "high")}
  <h2>二、疑似异常（建议当面核实或视觉复核）</h2>
  {_cards(meds, "med")}
  <h2>三、低风险提示</h2>
  {_cards(lows, "low")}
</body>
</html>"""
