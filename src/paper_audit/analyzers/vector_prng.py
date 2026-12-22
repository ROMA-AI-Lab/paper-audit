from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..config import ProjectConfig
from ..models import Finding, Severity

COMMON_SEEDS = [0, 1, 2, 3, 4, 7, 10, 12, 24, 42, 100, 123, 2024, 2025, 2026, 2027]
STREAM_LEN = 600


def _build_prng_bank() -> dict[str, np.ndarray]:
    """预生成常见 Python/NumPy PRNG 种子流（randn / rand / default_rng）。"""
    bank: dict[str, np.ndarray] = {}
    for seed in COMMON_SEEDS:
        rs = np.random.RandomState(seed)
        bank[f"np.random.seed({seed}):randn"] = rs.randn(STREAM_LEN)
        rs = np.random.RandomState(seed)
        bank[f"np.random.seed({seed}):rand"] = rs.rand(STREAM_LEN)

        rng = np.random.default_rng(seed)
        bank[f"default_rng({seed}):normal"] = rng.standard_normal(STREAM_LEN)
        rng = np.random.default_rng(seed)
        bank[f"default_rng({seed}):random"] = rng.random(STREAM_LEN)
    return bank


def _poly_orth_basis(m: int, deg: int = 3) -> np.ndarray:
    """构造长度 m、最高 deg 次多项式的正交规范基 Q，用于同步扣除曲线与候选流的平滑趋势。"""
    x = np.linspace(-1.0, 1.0, m)
    vander = np.vander(x, N=min(deg + 1, m - 2))
    q, _ = np.linalg.qr(vander)
    return q


def _match_prng_stream(
    y: np.ndarray, bank: dict[str, np.ndarray], threshold: float = 0.94
) -> tuple[str, float, int] | None:
    """
    在 PRNG 种子库中滑窗检索高相关噪声片段：
    - 模式 1（正交多项式子空间投影）：同时对曲线与候选窗口扣除 3 次平滑趋势，无损保留高频噪声指纹；
    - 模式 2（一阶差分）：拦截 cumsum 随机游走合成曲线。
    """
    n = len(y)
    if n < 15 or n > 400:
        return None

    best_match: tuple[str, float, int] | None = None

    # 模式 1: 同步正交多项式去趋势匹配 (趋势 + 独立 PRNG 噪声)
    q = _poly_orth_basis(n, deg=3)
    y_proj = y - q @ (q.T @ y)
    y_norm_val = float(np.linalg.norm(y_proj))
    if y_norm_val > 1e-8:
        y_unit = y_proj / y_norm_val
        for name, stream in bank.items():
            windows = np.lib.stride_tricks.sliding_window_view(stream, n)
            w_proj = windows - (windows @ q) @ q.T
            w_norms = np.linalg.norm(w_proj, axis=1)
            valid = w_norms > 1e-8
            if not np.any(valid):
                continue
            corrs = np.abs((w_proj[valid] @ y_unit) / w_norms[valid])
            idx = int(np.argmax(corrs))
            max_r = float(corrs[idx])
            if max_r >= threshold and (best_match is None or max_r > best_match[1]):
                orig_offset = int(np.flatnonzero(valid)[idx])
                best_match = (name, max_r, orig_offset)

    # 模式 2: 一阶差分匹配 (拦截分段线性 + cumsum PRNG 噪声)
    dy = np.diff(y)
    m = len(dy)
    if m >= 15:
        dy_c = dy - np.mean(dy)
        dy_norm = float(np.linalg.norm(dy_c))
        if dy_norm > 1e-8:
            dy_unit = dy_c / dy_norm
            for name, stream in bank.items():
                windows = np.lib.stride_tricks.sliding_window_view(stream, m)
                w_c = windows - windows.mean(axis=1, keepdims=True)
                w_norms = np.linalg.norm(w_c, axis=1)
                valid = w_norms > 1e-8
                if not np.any(valid):
                    continue
                corrs = np.abs((w_c[valid] @ dy_unit) / w_norms[valid])
                idx = int(np.argmax(corrs))
                max_r = float(corrs[idx])
                if max_r >= threshold and (best_match is None or max_r > best_match[1]):
                    orig_offset = int(np.flatnonzero(valid)[idx])
                    best_match = (f"{name} (cumsum)", max_r, orig_offset)

    return best_match


def _check_flat_linspace_tail(y: np.ndarray) -> bool:
    """检测曲线末尾是否存在异常完美的等差直线段（常见于人工补齐收敛段）。"""
    if len(y) < 20:
        return False
    tail = y[int(len(y) * 0.65) :]
    if len(tail) < 8:
        return False
    d1 = np.diff(tail)
    d2 = np.diff(d1)
    overall_std = float(np.std(np.diff(y)))
    if overall_std < 1e-6:
        return False
    return float(np.max(np.abs(d2))) < overall_std * 1e-4 and float(np.std(d1)) < overall_std * 1e-4


def _extract_pdf_polylines(pdf_path: Path) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    """提取 PDF 中疑似折线图曲线的矢量路径：(page_num, line_width, xs, ys)。"""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return []

    curves: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return curves

    for page_idx, page in enumerate(doc, start=1):
        for drawing in page.get_drawings():
            items = drawing.get("items", [])
            pts: list[tuple[float, float]] = []
            for item in items:
                if item[0] == "l":
                    p1, p2 = item[1], item[2]
                    if not pts or (abs(pts[-1][0] - p1.x) > 1e-3 or abs(pts[-1][1] - p1.y) > 1e-3):
                        pts.append((p1.x, p1.y))
                    pts.append((p2.x, p2.y))
            if len(pts) < 15:
                continue
            arr = np.array(pts, dtype=float)
            xs, ys = arr[:, 0], -arr[:, 1]
            dx = np.diff(xs)
            if np.mean(dx >= -1e-4) > 0.92 and (xs[-1] - xs[0]) > 20.0 and np.std(ys) > 1.0:
                width = float(drawing.get("width") or 1.0)
                curves.append((page_idx, width, xs, ys))
    doc.close()
    return curves


def _check_mean_vs_runs(
    pdf_name: str, curves: list[tuple[int, float, np.ndarray, np.ndarray]]
) -> list[Finding]:
    """检查同页同 X 轴区间内，粗均值线是否真的等于若干条细单次运行线的算术平均。"""
    findings: list[Finding] = []
    by_page: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    for p, w, xs, ys in curves:
        by_page.setdefault(p, []).append((w, xs, ys))

    for page_idx, page_curves in by_page.items():
        groups: dict[tuple[int, int, int], list[tuple[float, np.ndarray, np.ndarray]]] = {}
        for w, xs, ys in page_curves:
            key = (len(xs), round(xs[0] / 5), round(xs[-1] / 5))
            groups.setdefault(key, []).append((w, xs, ys))

        for _, grp in groups.items():
            if len(grp) < 4:
                continue
            widths = [g[0] for g in grp]
            max_w, min_w = max(widths), min(widths)
            if max_w <= min_w * 1.35:
                continue
            bold = [g for g in grp if g[0] >= max_w * 0.9]
            thin = [g for g in grp if g[0] <= min_w * 1.1]
            if len(bold) == 1 and 3 <= len(thin) <= 10:
                bold_y = bold[0][2]
                thin_mean = np.mean([t[2] for t in thin], axis=0)
                y_span = max(float(np.ptp(bold_y)), 1e-6)
                rel_err = float(np.mean(np.abs(bold_y - thin_mean))) / y_span
                if rel_err > 0.03:
                    findings.append(
                        Finding(
                            category="vector_prng",
                            severity=Severity.MEDIUM,
                            title="粗均值曲线与细运行曲线的算术平均不一致",
                            location=f"{pdf_name} (第 {page_idx} 页)",
                            evidence=(
                                f"检测到 1 条粗线 (width={max_w:.2f}) 与 {len(thin)} 条同轴细线，"
                                f"但粗线与细线均值相对偏差达 {rel_err * 100:.2f}%。"
                            ),
                            suggestion="核实是否先画均值线再叠加噪声生成细线，或仅展示部分 seed 的单次运行。",
                        )
                    )
    return findings


def _extract_tikz_series(tex_path: Path) -> list[tuple[int, np.ndarray]]:
    """提取 .tex 文件中 PGFPlots 的 \addplot coordinates { (x,y) ... } 精确数据。"""
    text = tex_path.read_text(encoding="utf-8", errors="ignore")
    results: list[tuple[int, np.ndarray]] = []
    pattern = re.compile(r"\\addplot[^\n]*coordinates\s*\{([^}]*)\}", re.DOTALL)
    for m in pattern.finditer(text):
        line_no = text[: m.start()].count("\n") + 1
        pairs = re.findall(r"\(\s*[-+\d.eE]+\s*,\s*([-+\d.eE]+)\s*\)", m.group(1))
        if len(pairs) >= 15:
            results.append((line_no, np.array([float(v) for v in pairs], dtype=float)))
    return results


def analyze_vector_pdfs_and_tikz(
    workspace: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], int]:
    """扫描工作区中所有矢量 PDF 图表和 TikZ 内联曲线。"""
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    bank = _build_prng_bank()
    pdf_files = list(workspace.rglob("*.pdf"))

    for pdf_path in pdf_files:
        rel = str(pdf_path.relative_to(workspace))
        if cfg.is_ignored(rel) or cfg.is_schematic(rel):
            continue
        curves = _extract_pdf_polylines(pdf_path)
        flagged_prng_on_pdf = False

        for page_idx, _, _, ys in curves:
            match = _match_prng_stream(ys, bank)
            if match and not flagged_prng_on_pdf:
                stream_name, corr, offset = match
                findings.append(
                    Finding(
                        category="vector_prng",
                        severity=Severity.HIGH,
                        title="矢量曲线残差命中常见伪随机数流（高度疑似 AI/脚本合成占位图）",
                        location=f"{rel} (第 {page_idx} 页)",
                        evidence=(
                            f"曲线长度 {len(ys)} 点，去趋势残差与 `{stream_name}` "
                            f"(偏移量 {offset}) 的相关系数达 r={corr:.5f}。"
                        ),
                        suggestion="立即向学生索要该图对应的原始实验数据文件与完整绘图脚本，确认是否误留占位图。",
                    )
                )
                flagged_prng_on_pdf = True

            if _check_flat_linspace_tail(ys):
                findings.append(
                    Finding(
                        category="vector_prng",
                        severity=Severity.MEDIUM,
                        title="矢量曲线末尾出现异常完美的等差直线段",
                        location=f"{rel} (第 {page_idx} 页)",
                        evidence=f"曲线后 35% 区间（共 {len(ys)} 点）二阶差分几乎严格为零。",
                        suggestion="检查是否使用了 `np.linspace` 补齐未跑完的后期 epoch。",
                    )
                )

        findings.extend(_check_mean_vs_runs(rel, curves))

    for tex_path in workspace.rglob("*.tex"):
        rel = str(tex_path.relative_to(workspace))
        if cfg.is_ignored(rel) or cfg.is_schematic(rel):
            continue
        for line_no, ys in _extract_tikz_series(tex_path):
            match = _match_prng_stream(ys, bank)
            if match:
                stream_name, corr, offset = match
                findings.append(
                    Finding(
                        category="vector_prng",
                        severity=Severity.HIGH,
                        title="TikZ 内联坐标数据命中常见伪随机数流",
                        location=f"{rel}:{line_no}",
                        evidence=f"序列长度 {len(ys)}，匹配 `{stream_name}` (offset={offset}, r={corr:.5f})。",
                        suggestion="检查该 TikZ 图表是否为概念示意图；若是实验图请替换为真实日志数据。",
                    )
                )

    return findings, len(pdf_files)
