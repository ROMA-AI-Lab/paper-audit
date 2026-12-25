"""位图曲线重建与形状取证（纯 PDF 输入的兜底桥）。

背景（2026-12-24 I2LDL 实战沉淀）：很多投稿把折线/散点图以位图切片嵌入，
``vector_curves_extracted`` 恒为 0，矢量取证失效。本模块不依赖矢量基元，
而是从 PDF 内嵌位图里：

1. **分离彩色数据曲线**（高饱和非灰像素 + 按色相分桶），灰度图无法按色分离则诚实跳过；
2. **trace 数据点**：按 x 分桶取 y 中位数，把曲线重建为「归一化点序列」；
3. **形状取证**：在归一化空间拟合理想函数（线性 / 二次 / 指数 / 对数 / sigmoid），
   结合「高频能量占比（平滑度）」「x 间距均匀度」，综合判定是否疑似
   「由解析函数 / AI 占位图光栅化生成」，而不是真实实验点。

诚实边界：无 OCR / opencv 依赖（纯 numpy+PIL+scipy），重建是**近似**，数值坐标
仅做归一化（不做绝对刻度标定，除非注入 OCR）。所有告警须视觉复核，命中「理想
函数」只报 MEDIUM（弱信号），绝不单凭拟合优度判造假。
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ..config import ProjectConfig
from ..models import Finding, Severity

# 候选理想函数：在 [0,1]^2 归一化空间拟合
_MODELS = ("linear", "quadratic", "exp_decay", "log", "sigmoid")

# 判定阈值（保守：命中须多信号共振，且要求视觉复核）
_R2_IDEAL = 0.9995          # 拟合优度：高于此判「异常贴合理想函数」
_MIN_POINTS = 12            # 最少数据点
_MIN_X_SPAN = 0.5           # x 覆盖范围下限（归一化）
_HF_RATIO = 0.03            # 高频能量占比（越低越平滑）
_SAT_THRESH = 45            # 饱和度阈值：高于此判「彩色数据像素」
_MIN_TRACE_BINS = 10        # 有效 trace 分桶数下限


def _embedded_bitmaps_rgb(pdf_path: Path) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """提取 PDF 内嵌位图，返回 (xref, page_index, rgb_array, gray_array)。"""
    import pymupdf

    out: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return out
    with doc:
        for pno in range(len(doc)):
            page = doc[pno]
            seen: set[int] = set()
            for im in page.get_images(full=True):
                xref = im[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    info = doc.extract_image(xref)
                except Exception:
                    continue
                pix = info.get("image")
                if pix is None:
                    continue
                try:
                    from PIL import Image

                    im_obj = Image.open(io.BytesIO(pix)).convert("RGB")
                    if im_obj.width < 120 or im_obj.height < 120:
                        continue
                    rgb = np.asarray(im_obj, dtype=np.uint8)
                    gray = np.asarray(im_obj.convert("L"), dtype=np.uint8)
                    out.append((xref, pno, rgb, gray))
                except Exception:
                    continue
    return out


def _is_colorful(rgb: np.ndarray) -> bool:
    """判断位图是否为彩色（含足够多的非灰彩色像素）。"""
    mx = rgb.astype(np.int16).max(axis=2)
    mn = rgb.astype(np.int16).min(axis=2)
    sat = mx - mn
    colored = sat > _SAT_THRESH
    frac = float(np.mean(colored))
    return frac >= 0.002  # 至少 0.2% 的像素是彩色的


def _data_mask(rgb: np.ndarray) -> np.ndarray:
    """分离「彩色数据像素」掩码：高饱和非灰像素（数据曲线/散点/彩色标注）。"""
    mx = rgb.astype(np.int16).max(axis=2)
    mn = rgb.astype(np.int16).min(axis=2)
    sat = mx - mn
    # 亮度适中的高饱和像素（排除纯白背景、纯黑文字/轴）
    lum = rgb.astype(np.int16).sum(axis=2) / 3.0
    return (sat > _SAT_THRESH) & (lum > 25) & (lum < 235)


def _hue_buckets(rgb: np.ndarray, mask: np.ndarray, n_buckets: int = 12) -> list[np.ndarray]:
    """把彩色数据像素按色相分桶，返回各桶的像素坐标掩码（用于分离多条曲线）。"""
    from PIL import Image

    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=np.int16)
    hue = hsv[..., 0]  # 0..255
    buckets: list[np.ndarray] = []
    width = 256 / n_buckets
    for i in range(n_buckets):
        lo = int(i * width)
        hi = int((i + 1) * width) if i < n_buckets - 1 else 256
        b = mask & (hue >= lo) & (hue < hi)
        if int(np.count_nonzero(b)) > 0:
            buckets.append(b)
    # 按像素数降序，只保留最大的前 4 个桶（多数图 ≤4 条曲线）
    buckets.sort(key=lambda m: int(np.count_nonzero(m)), reverse=True)
    return buckets[:4]


def _filter_noise(mask: np.ndarray, min_area: int = 40) -> np.ndarray:
    """去掉过小的孤立噪点（保留曲线主体）。"""
    from scipy.ndimage import label

    if not np.any(mask):
        return mask
    lbl, n = label(mask)
    out = np.zeros_like(mask)
    for i in range(1, n + 1):
        area = int(np.count_nonzero(lbl == i))
        if area >= min_area:
            out |= (lbl == i)
    return out


def _trace_curve(mask: np.ndarray, n_bins: int = 120) -> np.ndarray:
    """把曲线掩码 trace 成点序列：按 x 分桶取 y 中位数，返回 [[x, y], ...]（像素坐标）。"""
    ys, xs = np.nonzero(mask)
    if xs.size < _MIN_POINTS:
        return np.empty((0, 2), dtype=float)
    xmin, xmax = int(xs.min()), int(xs.max())
    if xmax <= xmin:
        return np.empty((0, 2), dtype=float)
    edges = np.linspace(xmin, xmax, n_bins + 1)
    pts: list[tuple[float, float]] = []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        sel = (xs >= lo) & (xs <= hi)
        if not np.any(sel):
            continue
        # 该 x 桶可能有多个 y（多交点/噪声），取中位数
        median_y = float(np.median(ys[sel]))
        pts.append(((lo + hi) / 2.0, median_y))
    if len(pts) < _MIN_TRACE_BINS:
        return np.empty((0, 2), dtype=float)
    arr = np.array(pts, dtype=float)
    # 按 x 排序
    arr = arr[np.argsort(arr[:, 0])]
    return arr


def _subpixel_trace(intensity: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """抗锯齿感知的亚像素折线重建：逐列抛物线峰值插值。

    旧 ``_trace_curve`` 用「x 分桶取中位数」，会抹掉亚像素级噪声（GGRP 的 rand 噪声
    幅度仅 ~1-2px），导致 seed 匹配失败。本函数对每列用抛物线插值（利用抗锯齿边缘
    的灰度梯度）把曲线峰值定位到亚像素，恢复可供 seed 指纹匹配的浮点精度点序列。

    intensity: HxW float64（通道主导强度，含抗锯齿边缘梯度）；
    mask: HxW bool（曲线像素区域，用于限定列与峰值搜索范围）。
    返回 (xs, ys)：亚像素像素坐标（x=列索引，y=峰值行）。
    """
    H, W = mask.shape
    yy = np.arange(H, dtype=np.float64)
    xs: list[float] = []
    ys: list[float] = []
    for xc in range(W):
        col_mask = mask[:, xc]
        if not col_mask.any():
            continue
        colw = np.where(col_mask, intensity[:, xc], 0.0)
        pk = int(np.argmax(colw))
        if pk <= 0 or pk >= H - 1:
            s = float(colw.sum())
            if s > 0:
                xs.append(float(xc))
                ys.append(float((colw * yy).sum() / s))
            continue
        im, i0, ip = colw[pk - 1], colw[pk], colw[pk + 1]
        den = im - 2 * i0 + ip
        sub = float(pk) if abs(den) < 1e-12 else pk + 0.5 * (im - ip) / den
        xs.append(float(xc))
        ys.append(sub)
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def _bitmap_seed_gaps_all(
    rgb: np.ndarray, rel: str, pno: int, xref: int
) -> list[Finding]:
    """通道主导分离 + 亚像素重建 + seed 断层检测（翻正 ETH Random Numbers 位图折线）。

    用「通道主导」（R/G/B 优势）而非 HSV 色相分离曲线——抗锯齿边缘像素的色相会
    轻微偏移而被色相分桶拆散，但通道主导掩码能完整保留核心 + 抗锯齿边缘，从而
    恢复亚像素精度的顶点噪声。
    """
    from scipy.ndimage import label as _label

    from .vector_prng import detect_bitmap_curve_seed_gap

    findings: list[Finding] = []
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    channels = {
        "blue": np.clip(b - np.maximum(r, g), 0, None),
        "red": np.clip(r - np.maximum(g, b), 0, None),
        "green": np.clip(g - np.maximum(r, b), 0, None),
    }
    for ch_name, intensity in channels.items():
        ch_mask = intensity > 15  # 含抗锯齿边缘（低阈值）
        if int(np.count_nonzero(ch_mask)) < 40:
            continue
        lbl, n = _label(ch_mask)
        for i in range(1, n + 1):
            comp = lbl == i
            if int(np.count_nonzero(comp)) < 40:
                continue
            # 剔除过窄连通域（图例横线、轴刻度等）
            ys_idx, xs_idx = np.nonzero(comp)
            if xs_idx.max() - xs_idx.min() < 15:
                continue
            xs, ys = _subpixel_trace(intensity, comp)
            if xs.size < 30:
                continue
            hit = detect_bitmap_curve_seed_gap(xs, ys)
            if not hit:
                continue
            level = hit.get("level", "confirmed")
            sev = Severity.HIGH if level == "confirmed" else Severity.MEDIUM
            title = (
                "位图折线亚像素重建后命中唯一伪随机 seed（seed 断层铁证：合成随机曲线）"
                if level == "confirmed"
                else "位图折线亚像素重建后疑似命中伪随机 seed（候选：需人工核查）"
            )
            findings.append(
                Finding(
                    category="bitmap_curve",
                    severity=sev,
                    title=title,
                    location=f"{rel}:p{pno + 1} (xref={xref})",
                    evidence=(
                        f"位图曲线 {xs.size} 点经亚像素重建 + {hit['variant']} 去趋势后，"
                        f"残差对 `{hit['stream']}` 相关系数 r={hit['corr']}，"
                        f"显著领先次优 seed（r={hit['second_corr']}，断层 gap={hit['gap']}）。"
                        f"真实实验曲线对任意 seed 均在白噪声水平，此断层表明曲线噪声"
                        f"由该 seed 的伪随机数流生成。"
                    ),
                    suggestion="向作者索要原始数据与绘图脚本；此位图曲线由脚本合成随机噪声的证据极强，请视觉复核。",
                    extra={"bitmap_seed_gap": hit, "channel": ch_name},
                )
            )
    return findings


def _normalize(pts: np.ndarray, h: int, w: int) -> np.ndarray:
    """把像素坐标归一化到 [0,1]^2（y 翻转：图像向下 → 数据向上）。"""
    if pts.shape[0] == 0:
        return pts
    x = (pts[:, 0]) / max(w - 1, 1)
    y = 1.0 - (pts[:, 1]) / max(h - 1, 1)
    return np.column_stack([x, y])


# ── 理想函数拟合 ──────────────────────────────────────────

def _fit_and_r2(x: np.ndarray, y: np.ndarray) -> dict:
    """对归一化点集拟合候选模型，返回 {model, r2, params} 的最优者。"""
    import warnings

    from scipy.optimize import curve_fit

    if x.size < _MIN_POINTS:
        return {"model": "", "r2": 0.0, "params": None}

    def linear(x, a, b):
        return a * x + b

    def quadratic(x, a, b, c):
        return a * x * x + b * x + c

    def exp_decay(x, a, b, c):
        return a * np.exp(-np.clip(b * x, -50, 50)) + c

    def log(x, a, b):
        return a * np.log(x + 1e-3) + b

    def sigmoid(x, a, b, c, d):
        return a / (1.0 + np.exp(-np.clip(b * (x - c), -50, 50))) + d

    candidates = [
        ("linear", linear, [1.0, 0.0]),
        ("quadratic", quadratic, [1.0, 1.0, 0.0]),
        ("exp_decay", exp_decay, [1.0, 5.0, 0.0]),
        ("log", log, [0.5, 1.0]),
        ("sigmoid", sigmoid, [1.0, 8.0, 0.5, 0.0]),
    ]

    best = {"model": "", "r2": 0.0, "params": None}
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-12:
        return best  # 退化：y 几乎常数，不算理想函数
    with np.errstate(over="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn, p0 in candidates:
            try:
                popt, _ = curve_fit(fn, x, y, p0=p0, maxfev=20000)
                pred = fn(x, *popt)
                ss_res = float(np.sum((y - pred) ** 2))
                r2 = 1.0 - ss_res / ss_tot
            except Exception:
                continue
            if r2 > best["r2"]:
                best = {"model": name, "r2": r2, "params": [float(v) for v in popt]}
    return best


def _x_uniformity(pts: np.ndarray) -> float:
    """x 间距均匀度（变异系数 CV），越小越均匀。"""
    if pts.shape[0] < 3:
        return 1.0
    dx = np.diff(np.sort(pts[:, 0]))
    dx = dx[dx > 1e-6]
    if dx.size < 2:
        return 0.0
    return float(np.std(dx) / (np.mean(dx) + 1e-9))


def _high_freq_ratio(gray: np.ndarray) -> float:
    """整图高频能量占比（越低越平滑，复用 pdf_bitmap 思路）。"""
    from scipy.ndimage import gaussian_filter

    g = gray.astype(np.float64)
    smooth = gaussian_filter(g, sigma=1.5)
    high_freq = np.abs(g - smooth)
    total_energy = float(np.sum(np.abs(g - g.mean())))
    if total_energy <= 1e-6:
        return 0.0
    return float(np.sum(high_freq)) / total_energy


def _reconstruct_pdf(
    pdf_path: Path, rel: str, cfg: ProjectConfig, max_curves: int
) -> tuple[list[Finding], list[dict], int]:
    """对单个 PDF 做位图曲线重建，返回 (findings, curves, count)。"""
    findings: list[Finding] = []
    curves: list[dict] = []
    count = 0

    bitmaps = _embedded_bitmaps_rgb(pdf_path)
    if not bitmaps:
        return findings, curves, 0

    ideal_flags = 0
    for xref, pno, rgb, gray in bitmaps:
        if not _is_colorful(rgb):
            continue
        mask = _filter_noise(_data_mask(rgb))
        if int(np.count_nonzero(mask)) < _MIN_POINTS:
            continue
        buckets = _hue_buckets(rgb, mask)
        if not buckets:
            continue
        h, w = gray.shape
        hf = _high_freq_ratio(gray)

        for bi, bm in enumerate(buckets):
            if count >= max_curves:
                break
            pts = _trace_curve(bm)
            if pts.shape[0] < _MIN_POINTS:
                continue
            norm = _normalize(pts, h, w)
            fit = _fit_and_r2(norm[:, 0], norm[:, 1])
            x_span = float(norm[:, 0].max() - norm[:, 0].min())
            unif = _x_uniformity(norm)

            record = {
                "xref": xref,
                "page": pno + 1,
                "curve_index": bi,
                "n_points": int(norm.shape[0]),
                "best_model": fit["model"],
                "r2": round(fit["r2"], 6),
                "params": fit["params"],
                "x_span": round(x_span, 3),
                "x_uniformity": round(unif, 4),
                "high_freq_energy_ratio": round(hf, 4),
                "points_normalized": [
                    [round(float(px), 5), round(float(py), 5)] for px, py in norm
                ][:120],
            }
            curves.append(record)
            count += 1

            # 综合判定「疑似理想函数 / 占位曲线」：高拟合 + 宽覆盖 + 平滑 + 多点共振
            ideal = (
                fit["r2"] >= _R2_IDEAL
                and x_span >= _MIN_X_SPAN
                and hf <= _HF_RATIO
                and int(norm.shape[0]) >= _MIN_POINTS
            )
            if ideal:
                ideal_flags += 1
                findings.append(
                    Finding(
                        category="bitmap_curve",
                        severity=Severity.MEDIUM,
                        title="位图曲线异常贴合理想函数（疑似解析函数/占位曲线光栅化）",
                        location=f"{rel}:p{pno + 1} (xref={xref})",
                        evidence=(
                            f"重建曲线 {bi + 1}（{int(norm.shape[0])} 点）对「{fit['model']}」"
                            f"拟合 R²={fit['r2']:.6f}（阈值≥{_R2_IDEAL}），x 覆盖 {x_span:.2f}，"
                            f"高频能量占比 {hf:.4f}（≤{_HF_RATIO}），x 间距变异系数 {unif:.3f}。"
                            f"曲线缺乏真实实验应有的像素级抖动，疑似由解析函数/AI 占位图直接光栅化。"
                        ),
                        suggestion="向作者索要原始实验数据与绘图脚本；视觉复核曲线是否为真实运行结果。",
                        extra={"reconstruction": record},
                    )
                )

        # 位图曲线 seed 断层检测（通道主导分离 + 亚像素重建 + seed 指纹，翻正 Random Numbers 位图折线）
        findings.extend(_bitmap_seed_gaps_all(rgb, rel, pno, xref))

    return findings, curves, count


def reconstruct_bitmap_curves(
    pdf_dir: Path | str, cfg: ProjectConfig | None = None, max_curves: int = 40
) -> tuple[list[Finding], list[dict], int]:
    """对目录（或单个文件）下的 PDF 做位图曲线重建 + 形状取证。

    返回 (findings, reconstructed_curves, count)：
    - findings：疑似「理想函数 / 占位曲线」的 MEDIUM 告警（须视觉复核）；
    - reconstructed_curves：每张位图的归一化重建点序列与形状指纹（供 LLM / 人工
      做正文↔图一致性核对，并落盘到证据目录）；
    - count：成功重建的曲线数（受 max_curves 上限约束）。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    curves: list[dict] = []
    count = 0

    root = Path(pdf_dir)
    if root.is_file():
        pdfs: list[tuple[Path, str]] = [(root, root.name)]
    elif root.is_dir():
        pdfs = [
            (p, str(p.relative_to(root)))
            for p in sorted(root.rglob("*.pdf"))
            if not cfg.is_ignored(str(p.relative_to(root)))
        ]
    else:
        return findings, curves, 0

    for pdf_path, rel in pdfs:
        f, c, n = _reconstruct_pdf(pdf_path, rel, cfg, max_curves - count)
        findings.extend(f)
        curves.extend(c)
        count += n
        if count >= max_curves:
            break

    return findings, curves, count
