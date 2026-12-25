from __future__ import annotations

import html

from .models import AuditSummary, Severity

ICON = {
    Severity.HIGH: "🔴",
    Severity.MEDIUM: "🟡",
    Severity.LOW: "🟠",
    Severity.INFO: "🟢",
}

STATUS_BADGE = {
    "pending": "待复核",
    "confirmed": "已确认",
    "downgraded": "已降级（误报/解释成立）",
}


def _status_text(f) -> str:
    if getattr(f, "review_status", "pending") == "pending":
        return ""
    tag = STATUS_BADGE.get(f.review_status, f.review_status)
    ev = getattr(f, "review_evidence", "")
    return f"  \n   - **复核状态**: {tag}" + (f"；证据：{ev}" if ev else "")


def _next_steps(summary: AuditSummary) -> list[str]:
    """按本轮实际输入/开关，生成「如何进一步发挥最强性能」的针对性引导。

    每条引导都指向一个「补上就能解锁更深取证」的可执行动作，让用户顺着进阶
    指南方向自行配置更强的能力。完整方法论见 ADVANCED.md 与 examples/。
    """
    tips: list[str] = []
    gave_src = bool(summary.overleaf_source)
    gave_code = bool(summary.github_source)

    # 输入源分层：缺哪层提示哪层
    if not gave_src and not gave_code:
        tips.append(
            "本轮只给了 PDF，未提供 LaTeX 源码与代码仓库。补上 `--overleaf <源码目录>`"
            "（务必含 `figures/` 图片素材）与 `--github <代码仓库>`（务必含数据文件），"
            "可解锁精确表格算术、bib↔cite 全量比对、AST 代码追踪、notebook 对账与数据泄漏检测。"
        )
    else:
        if not gave_src:
            tips.append(
                "本轮未提供 LaTeX 源码。补上 `--overleaf <源码目录>` 可解锁精确表格算术"
                "（GRIM/加总/跨表一致性）与 bib↔cite 全量比对——PDF 层的表格提取只是近似。"
            )
        if not gave_code:
            tips.append(
                "本轮未提供代码仓库。补上 `--github <代码仓库>` 可解锁 AST 代码追踪、复现命令、"
                "数据泄漏检测——这是唯一能追溯随机种子与数据血缘的一层。"
            )

    # 联网核验
    pdf_ref = summary.coverage.get("pdf_references")
    bib_ref = summary.coverage.get("bib_verifier")
    if pdf_ref and pdf_ref.status == "skipped" and "离线" in pdf_ref.reason:
        tips.append(
            "本轮用了 `--offline`，跳过了引文联网核验。去掉 `--offline` 可联网核验引文四元组"
            "（标题+首作者+年份+出处），能揪出「同标题、错作者/错年份」的张冠李戴。"
        )
    elif bib_ref and bib_ref.status == "skipped" and "离线" in bib_ref.reason:
        tips.append(
            "本轮用了 `--offline`，跳过了引文联网核验。去掉 `--offline` 可联网核验引文四元组。"
        )

    # 大模型注入
    tfc = summary.coverage.get("text_figure_consistency")
    if tfc and tfc.status != "ran":
        tips.append(
            "本轮未注入文本大模型。加 `--llm-cmd 'python3 examples/my_llm.py'` 可自动判"
            "「正文声称↔表格数值」的语义矛盾。"
        )
    vlm = summary.coverage.get("vlm_review")
    if vlm and vlm.status == "skipped" and summary.visual_forensics:
        tips.append(
            f"本轮渲染了 {len(summary.visual_forensics)} 张位图表格页（`visual_forensics/`），"
            "可让宿主智能体自带视觉逐一读图核对（零配置），或用 `--vlm-cmd` 接视觉大模型批量读。"
        )

    # 基线对表与真值库
    sp = summary.coverage.get("source_paper_truth")
    if sp and sp.status == "skipped":
        tips.append(
            "本轮未做 baseline 源论文对表。把 baseline 的源论文 PDF 放入一个目录并用 "
            "`--source-papers <dir>` 重跑，可实锤「压基线只降不升」（ETH HiKGR 手法）；"
            "长期审同一领域还可构建私有真值库反复复用。"
        )

    # 原始数据 + 绘图脚本复现（最后一层取证）
    rr = summary.coverage.get("raw_data_reproduce")
    if rr and rr.status == "skipped":
        tips.append(
            "本轮未提供原始数据。加 `--raw-data <目录>`（.npy/.csv/.json 数据文件 + 按 `--dump` 协议"
            "重跑的 .py 绘图脚本），可把「疑似占位曲线」升级为「重跑复现、逐点比对」的实锤——"
            "这是当前唯一能把曲线真伪做成硬证据的一层，示例见 `examples/reproduce_example.py`。"
        )

    # 通用收口
    tips.append(
        "完整方法论见 `ADVANCED.md`（如何发挥最强性能），复制即用脚本见 `examples/` 目录"
        "（`my_llm.py` / `my_vlm.py` / `run_audit.sh` 三档位 / 阈值配置）。"
    )
    return tips


def render_markdown(summary: AuditSummary, role: str = "advisor") -> str:
    title = (
        "# 📋 论文投稿前诚信与一致性体检报告（导师审阅版）"
        if role == "advisor"
        else "# ✅ 论文投稿前自检报告（学生自测版）"
    )
    highs = [f for f in summary.findings if f.severity == Severity.HIGH]
    meds = [f for f in summary.findings if f.severity == Severity.MEDIUM]
    lows = [f for f in summary.findings if f.severity in (Severity.LOW, Severity.INFO)]
    reviewed = [f for f in summary.findings if getattr(f, "review_status", "pending") != "pending"]
    downgraded = [f for f in summary.findings if getattr(f, "review_status", "") == "downgraded"]
    ran = [k for k, v in summary.coverage.items() if v.status == "ran"]
    skipped = [k for k, v in summary.coverage.items() if v.status != "ran"]

    lines = [
        title,
        "",
        "> **边界声明**：本报告列出的是「需核实的疑点」，不是造假认定。🔴 高危＝需作者书面澄清；"
        "「0 提取 / 0 告警」不等于无问题，请结合下方覆盖度判断本轮实际检验范围。",
        "",
        "## 一、扫描总览",
        f"- **PDF 论文源**: `{summary.pdf_source or '未提供'}`",
        f"- **Overleaf / 源码源**: `{summary.overleaf_source or '未提供'}`",
        f"- **GitHub / 代码源**: `{summary.github_source or '未提供'}`",
        (
            f"- **矢量基元提取**: `.pdf` {summary.pdf_files} 个 | "
            f"**曲线 {summary.vector_curves_extracted} 条** | "
            f"**散点组 {summary.scatter_groups_extracted} 组** | "
            f"**误差阴影带 {summary.error_bands_extracted} 条**"
        ),
        (
            f"- **源码与表格覆盖**: `.tex` {summary.tex_files} 个 | 位图 {len(summary.image_files)} 张 | "
            f"`.xlsx` {summary.excel_files} 个 | 数值表格 {summary.tables_checked} 张（LaTeX + PDF） | "
            f"参考文献 {summary.bib_entries_checked} 篇 | Python 文件 {summary.py_files_checked} 个"
        ),
        (
            f"- **纯 PDF 表格取证**: `find_tables()` 提取数值表 {summary.pdf_tables_checked} 张 "
            f"（自动执行 8 类内部一致性 + 跨表一致性检测，告警需视觉复核）"
        ),
        f"- **风险汇总**: 🔴 高危 `{len(highs)}` 项 | 🟡 待核实 `{len(meds)}` 项 | 🟠/🟢 提示 `{len(lows)}` 项"
        + (f" | 已复核 `{len(reviewed)}` 项（其中已降级 `{len(downgraded)}` 项）" if reviewed else ""),
        f"- **本轮覆盖**: 已执行 `{len(ran)}` 个模块，未执行 `{len(skipped)}` 个（详见第五节覆盖度清单）",
        "",
    ]

    def _emit_section(heading: str, items: list) -> None:
        lines.append(f"## {heading}")
        if not items:
            lines.append("- 无异常。")
            lines.append("")
            return
        for idx, f in enumerate(items, start=1):
            tag = f"`{f.uid}` " if getattr(f, "uid", "") else ""
            lines.append(f"{idx}. {tag}**{ICON[f.severity]} [{f.category}] {f.title}**")
            lines.append(f"   - **位置**: `{f.location}`")
            lines.append(f"   - **证据**: {f.evidence}")
            lines.append(f"   - **建议**: {f.suggestion}")
            st = _status_text(f)
            if st:
                lines.append(st)
        lines.append("")

    _emit_section("二、高危红灯（必须核查/修正）", highs)
    _emit_section("三、疑似异常（建议当面核实或视觉复核）", meds)
    _emit_section("四、低风险提示", lows)

    sec = 5
    if summary.ipynb_digests:
        lines.append(f"## {sec}、仓库 Notebook 残余指标摘要（供人工/Agent 对账）")
        for d in summary.ipynb_digests:
            lines.append(f"- **`{d['file']}`**:")
            for sample in d["sample_metrics"][:6]:
                lines.append(f"  - `{sample}`")
        lines.append("")
        sec += 1

    if summary.visual_forensics:
        lines.append(f"## {sec}、视觉兜底清单（疑似位图表格页）")
        lines.append(
            "以下页面结果表无法被文本提取，已渲染高清 PNG。默认由宿主智能体（WorkBuddy/Codex 等）"
            "**用自身视觉能力直接读这些 PNG**，零配置零 API key；如需全自动批量，"
            "可用 `--vlm-cmd` 接入外部视觉大模型（结果作为辅助证据附在下方）。"
        )
        vlm_map = {r.get("png"): r for r in summary.vlm_reviews}
        for p in summary.visual_forensics:
            lines.append(f"- `{p}`")
            r = vlm_map.get(p)
            if r and r.get("output"):
                lines.append(f"  - VLM 复核（辅助证据）：{r['output'][:300]}")
            elif r and r.get("error"):
                lines.append(f"  - VLM 复核失败：{r['error'][:200]}")
        lines.append("")
        sec += 1

    if summary.repro_comparisons:
        lines.append(f"## {sec}、复现对表（原始数据 + 绘图脚本逐点比对）")
        lines.append(
            "以下把 `--raw-data` 提供的复现曲线与论文呈现曲线做归一化逐点比对。"
            "`label` 为 `match`＝吻合（复现通过，可为疑似占位曲线降级背书）；"
            "`partial`＝部分偏离（存疑，需确认配对/刻度）；`mismatch`＝显著不符（见高危节）。"
            "比对基于归一化形状，坐标刻度/量纲差异须人工最终确认。"
        )
        for rec in summary.repro_comparisons:
            icon = {"match": "✅", "partial": "🟡", "mismatch": "🔴"}.get(rec.get("label"), "·")
            lines.append(
                f"- {icon} `{rec.get('paper_curve')}` ↔ `{rec.get('repro_curve')}`"
                f"（RMSE={rec.get('rmse')}，r={rec.get('pearson_r')}，"
                f"max_dev={rec.get('max_dev')}，n={rec.get('n_pts')}）"
            )
        lines.append("")
        sec += 1

    lines.append(f"## {sec}、覆盖度与运行指纹")
    if summary.coverage:
        for name, c in summary.coverage.items():
            mark = "✅ ran" if c.status == "ran" else ("⏭️ skipped" if c.status == "skipped" else "⚠️ unavailable")
            detail = f"（{c.reason}）" if c.reason else ""
            lines.append(f"- `{name}`: {mark}，计数 {c.count}{detail}")
    else:
        lines.append("- 未记录覆盖度信息。")
    fp = summary.fingerprint
    if fp:
        lines.append(f"- **引擎版本**: `{fp.get('engine_version', 'N/A')}` | **生成时间**: `{fp.get('generated_at', 'N/A')}`")
        for src, info in (fp.get("inputs") or {}).items():
            digest = info.get("sha256")
            if digest:
                lines.append(f"  - 输入 `{src}`: sha256 `{digest[:16]}…`，{info.get('size', 0)} bytes")
            else:
                lines.append(f"  - 输入 `{src}`: `{info.get('value', 'N/A')}`（非本地文件，未计算哈希）")
        th = fp.get("thresholds") or {}
        if th:
            lines.append(f"- **生效阈值**: `{th}`")
    if summary.evidence_dir:
        lines.append(f"- **证据目录**: `{summary.evidence_dir}`（含提取的位图、JSON 结构化告警；已保留以便复现）")
    lines.append("")

    sec += 1
    lines.append(f"## {sec}、如何进一步发挥工具的强大性能？")
    lines.append(
        "以下是针对本轮输入与开关的**可执行升级建议**——每补一项，就解锁更深一层的取证："
    )
    for tip in _next_steps(summary):
        lines.append(f"- {tip}")
    lines.append("")
    return "\n".join(lines)


def render_html(summary: AuditSummary, role: str = "advisor") -> str:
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
            st = ""
            if getattr(f, "review_status", "pending") != "pending":
                st = (
                    f'<div class="meta"><b>复核状态：</b>{html.escape(STATUS_BADGE.get(f.review_status, f.review_status))}'
                    + (f" — {html.escape(getattr(f, 'review_evidence', ''))}" if getattr(f, "review_evidence", "") else "")
                    + "</div>"
                )
            parts.append(
                f"""<div class="card {badge_cls}">
  <div class="card-head">
    <span class="badge {badge_cls}">{html.escape(f.severity.value)} · {html.escape(f.category)}</span>
    {'<code>' + html.escape(getattr(f, 'uid', '')) + '</code> ' if getattr(f, 'uid', '') else ''}<strong>{html.escape(f.title)}</strong>
  </div>
  <div class="meta"><b>位置：</b><code>{html.escape(f.location)}</code></div>
  <div class="meta"><b>证据：</b>{html.escape(f.evidence)}</div>
  <div class="meta"><b>建议：</b>{html.escape(f.suggestion)}</div>
  {st}
</div>"""
            )
        return "\n".join(parts)

    cov_rows = "\n".join(
        f"<li><code>{html.escape(k)}</code>: {html.escape(v.status)} ({v.count}) {html.escape(v.reason)}</li>"
        for k, v in summary.coverage.items()
    ) or "<li>未记录覆盖度信息。</li>"
    next_rows = "\n".join(f"<li>{html.escape(t)}</li>" for t in _next_steps(summary))
    fp = summary.fingerprint
    fp_lines = []
    if fp:
        fp_lines.append(
            f"引擎 {html.escape(str(fp.get('engine_version', 'N/A')))} · "
            f"生成于 {html.escape(str(fp.get('generated_at', 'N/A')))}"
        )
        for src, info in (fp.get("inputs") or {}).items():
            digest = info.get("sha256")
            if digest:
                fp_lines.append(
                    f"输入 {html.escape(src)}：sha256 <code>{html.escape(digest[:16])}…</code>"
                    f"（{info.get('size', 0)} bytes）"
                )
            else:
                fp_lines.append(
                    f"输入 {html.escape(src)}：<code>{html.escape(str(info.get('value', 'N/A')))}</code>（非本地文件，未计算哈希）"
                )
        th = fp.get("thresholds") or {}
        if th:
            fp_lines.append(f"生效阈值：<code>{html.escape(str(th))}</code>")
    fp_block = "<br/>".join(fp_lines)

    repro_block = ""
    if summary.repro_comparisons:
        icon = {"match": "✅", "partial": "🟡", "mismatch": "🔴"}
        parts = []
        for r in summary.repro_comparisons:
            label = r.get("label", "")
            parts.append(
                f"{icon.get(label, '·')} <code>{html.escape(str(r.get('paper_curve')))}</code> ↔ "
                f"<code>{html.escape(str(r.get('repro_curve')))}</code>"
                f"（RMSE={r.get('rmse')}，r={r.get('pearson_r')}，max_dev={r.get('max_dev')}）"
            )
        repro_block = (
            '<h2>复现对表（原始数据 + 绘图脚本逐点比对）</h2><p class="meta">'
            + "；".join(parts)
            + "</p>"
        )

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
  .note {{ background: #f9fafb; border-left: 4px solid #6b7280; padding: 10px 14px; font-size: 13px; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 3px; font-size: 13px; }}
  .empty {{ color: #6b7280; font-size: 14px; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="note"><b>边界声明：</b>本报告列出的是「需核实的疑点」，不是造假认定。🔴 高危＝需作者书面澄清；「0 提取 / 0 告警」不等于无问题，请结合覆盖度判断实际检验范围。</p>
  <p class="meta"><b>PDF 论文源：</b><code>{html.escape(summary.pdf_source or "未提供")}</code><br/>
  <b>Overleaf / 源码源：</b><code>{html.escape(summary.overleaf_source or "未提供")}</code><br/>
  <b>GitHub / 代码源：</b><code>{html.escape(summary.github_source or "未提供")}</code><br/>
  <b>矢量提取统计：</b>.pdf {summary.pdf_files}（曲线 {summary.vector_curves_extracted} | 散点组 {summary.scatter_groups_extracted} | 误差带 {summary.error_bands_extracted}）<br/>
  <b>纯 PDF 表格取证：</b>find_tables() 数值表 {summary.pdf_tables_checked} 张（数值表格合计 {summary.tables_checked} 张）</p>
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
  {repro_block}
  <h2>四、覆盖度与运行指纹</h2>
  <p class="meta">{fp_block}</p>
  <ul>{cov_rows}</ul>
  {'<p class="meta"><b>证据目录：</b><code>' + html.escape(summary.evidence_dir or '') + '</code></p>' if summary.evidence_dir else ''}
  <h2>五、如何进一步发挥工具的强大性能？</h2>
  <p class="meta">以下是针对本轮输入与开关的可执行升级建议——每补一项，就解锁更深一层的取证：</p>
  <ul>{next_rows}</ul>
</body>
</html>"""
