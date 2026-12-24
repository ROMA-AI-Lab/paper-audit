"""纯位图表格视觉兜底：把「结果表是位图切片」的页渲染成高清 PNG，供人工 / 视觉大模型核对。

背景：某些投稿把结果表直接以图片切片嵌入 PDF（正文/标题可提取，但表格数字是
像素），`page.find_tables()` 会读不出表格结构，`analyze_pdf_tables` 于是返回 0 张
数值表——表格算术、p 值可行性、源论文对表等整套数值取证在该文上**整体空转**。

本模块做两件确定性的事（零新依赖，复用 PyMuPDF）：
1. **定位**：找出「页内确有表格标题（Table N）但提取不到有效数值表」的页，
   或以「数字密度高但无表格结构」兜底无标题的位图结果表页；
2. **渲染**：把命中页按 3× 缩放渲染成 PNG 落盘 `visual_forensics/`，供人工逐张
   放大核对，或作为**递图给视觉大模型（VLM）的输入**。

刻意**不做**：OCR 精确刻度标定 / 单元格数字自动读数——那一步的非确定性太强，
交给下游 VLM 或人工更可靠，本模块只保证「有图可看、可复现」。VLM 复核结论应
视为需人工最终拍板的辅助证据，不替代 PRNG 指纹、表格算术等确定性硬证据。
"""

from __future__ import annotations

import re
from pathlib import Path

try:  # PyMuPDF >= 1.24 推荐入口
    import pymupdf as fitz
except ImportError:  # pragma: no cover - 老版本兼容
    import fitz

from ..config import ProjectConfig
from ..models import Finding, Severity
from .pdf_table_forensics import _build_table, _page_captions

# 渲染缩放（3× ≈ 216 DPI，A4 约 1788×2527，够肉眼/VLM 读数字）
ZOOM = 3.0
# 单次渲染页数上限，防止公式密集的论文误命中过多页导致证据目录膨胀
MAX_PAGES = 30
# 数字密度兜底阈值：数字字符 ≥ 80 且占比 ≥ 10%（公式页虽有数字但通常夹杂大量字母/符号）
_DENSE_MIN_DIGITS = 80
_DENSE_MIN_RATIO = 0.10

# 宽松表格标题检测：Table/TABLE/Tab. + 编号（阿拉伯或罗马），不要求后跟冒号
_TABLE_REF = re.compile(r"\b(?:Table|TABLE|Tab\.)\s*(\d+|[IVX]+)\b")


def _has_table_caption(text: str) -> bool:
    return bool(_TABLE_REF.search(text or ""))


def _digit_density(text: str) -> tuple[int, float]:
    """返回（数字字符数, 数字占比）。"""
    if not text:
        return 0, 0.0
    digits = sum(1 for c in text if c.isdigit())
    return digits, digits / len(text)


def _page_has_valid_table(page: object, rel: str, page_no: int) -> bool:
    """该页是否至少有一个能被构建成有效数值表的 find_tables 结果。"""
    try:
        found = page.find_tables()
    except Exception:
        return False
    captions = _page_captions(page)
    for idx, tab in enumerate(found.tables, start=1):
        try:
            raw_rows = tab.extract()
        except Exception:
            continue
        caption = captions[min(idx - 1, len(captions) - 1)] if captions else f"Table @{page_no}"
        if _build_table(raw_rows, rel, page_no, caption, idx) is not None:
            return True
    return False


def render_bitmap_table_pages(
    workspace: Path,
    out_dir: Path,
    cfg: ProjectConfig | None = None,
    max_pages: int = MAX_PAGES,
    zoom: float = ZOOM,
    export_prefix: str = "visual_forensics",
) -> tuple[list[Finding], list[str], int]:
    """定位并渲染疑似位图表格页。

    返回 (findings, exported_rel_paths, page_count)：
    - findings：一条汇总 INFO（若命中页 > 0），列明每页页号与命中理由；
    - exported_rel_paths：相对证据目录的 PNG 路径（如 ``visual_forensics/xxx.png``），
      由 ``export_prefix`` 决定前缀，供报告「视觉兜底清单」与下游 VLM 读取；
    - page_count：命中并渲染的页数（受 max_pages 上限约束）。
    """
    cfg = cfg or ProjectConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    findings: list[Finding] = []
    exported: list[str] = []
    hits: list[dict] = []

    pdfs = sorted(
        p for p in workspace.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(workspace)))
    )

    for pdf_path in pdfs:
        rel = str(pdf_path.relative_to(workspace))
        try:
            doc = fitz.open(pdf_path)
        except Exception:
            continue
        with doc:
            for page_no, page in enumerate(doc, start=1):
                if len(hits) >= max_pages:
                    break
                text = ""
                try:
                    text = page.get_text()
                except Exception:
                    pass
                has_caption = _has_table_caption(text)
                digits, ratio = _digit_density(text)

                reason = ""
                if has_caption and not _page_has_valid_table(page, rel, page_no):
                    reason = "页含表格标题，但 find_tables 提取不到有效数值表（疑似表格为位图切片）"
                elif not has_caption and digits >= _DENSE_MIN_DIGITS and ratio >= _DENSE_MIN_RATIO:
                    reason = f"页面数字密度高（{digits} 个数字，占比 {ratio:.2%}）但无表格结构（疑似无标题位图结果表）"
                if not reason:
                    continue

                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
                except Exception:
                    continue
                stem = pdf_path.stem
                target = out_dir / f"{stem}_p{page_no:03d}_table.png"
                pix.save(str(target))
                exported.append(f"{export_prefix}/{target.name}")
                hits.append(
                    {
                        "file": rel,
                        "page": page_no,
                        "reason": reason,
                        "digits": digits,
                        "ratio": round(ratio, 4),
                        "png": f"{export_prefix}/{target.name}",
                    }
                )
            if len(hits) >= max_pages:
                break

    if hits:
        shown = hits[:20]
        more = len(hits) - len(shown)
        lines = [
            f"- `{h['file']}` p{h['page']}: {h['reason']}（数字 {h['digits']} 个）→ `{h['png']}`"
            for h in shown
        ]
        if more:
            lines.append(f"- …另有 {more} 页，见 {out_dir}/ 目录。")
        findings.append(
            Finding(
                category="visual_table_fallback",
                severity=Severity.INFO,
                title=f"检测到 {len(hits)} 个疑似位图表格页，已渲染高清 PNG 供视觉/大模型核对",
                location="visual_table_fallback",
                evidence=(
                    "以下页面的结果表无法被 find_tables 提取为数值表，表格算术、p 值可行性、"
                    "源论文对表等数值取证在这些页上会空转，已渲染 PNG 落盘：\n"
                    + "\n".join(lines)
                ),
                suggestion=(
                    "打开 visual_forensics/ 目录逐张放大核对数字；或把 PNG 交给视觉大模型"
                    "（GPT-4V/Claude/Qwen-VL/GLM-4V 等）读图，读出刻度与单元格数值后与正文比对。"
                    "VLM 结论属辅助证据，须人工最终确认。"
                ),
                extra={"hit_pages": hits, "exported": exported},
            )
        )

    return findings, exported, len(hits)
