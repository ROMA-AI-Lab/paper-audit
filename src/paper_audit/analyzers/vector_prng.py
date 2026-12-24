from __future__ import annotations

import random as py_random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..config import ProjectConfig
from ..models import Finding, Severity

TOP_SEEDS = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 17, 21, 24, 32,
    42, 64, 99, 100, 123, 2024, 2025, 2026, 2027, 3407,
]
EXTRA_SEEDS = [s for s in range(50) if s not in TOP_SEEDS] + [
    77, 88, 111, 200, 256, 512, 1000, 1024, 1234, 2020, 2021, 2022, 2023, 4242, 9999,
]
STREAM_LEN = 4096


@dataclass
class VectorCurve:
    page_idx: int
    width: float
    opacity: float
    color: tuple[int, int, int]
    xs: np.ndarray
    ys: np.ndarray


@dataclass
class ScatterSeries:
    page_idx: int
    color: tuple[int, int, int]
    xs: np.ndarray
    ys: np.ndarray


@dataclass
class ShadedBand:
    page_idx: int
    color: tuple[int, int, int]
    xs: np.ndarray
    half_widths: np.ndarray
    center_ys: np.ndarray


def _moving_avg(x: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(x, np.ones(k, dtype=float) / k, mode="same")


class FastPRNGBank:
    """基于 2D 批量 FFT 的高速 PRNG 子空间滑动相关检索引擎。"""

    def __init__(self, names: list[str], mat: np.ndarray):
        self.names = names
        self.mat = mat.astype(np.float64, copy=False)
        self.L = mat.shape[1]
        self.fft_n = 1 << (self.L - 1).bit_length()
        if self.fft_n < self.L:
            self.fft_n *= 2
        self.fft_mat = np.fft.rfft(self.mat, n=self.fft_n, axis=1)
        sq = self.mat ** 2
        self.csq = np.concatenate([np.zeros((len(names), 1)), np.cumsum(sq, axis=1)], axis=1)

    def _xcorr_batch(self, kernel: np.ndarray) -> np.ndarray:
        m = len(kernel)
        kf = np.fft.rfft(kernel[::-1], n=self.fft_n)
        conv = np.fft.irfft(self.fft_mat * kf[None, :], n=self.fft_n, axis=1)
        return conv[:, m - 1 : self.L]

    def match(self, y: np.ndarray, deg: int, threshold: float) -> tuple[str, float, int] | None:
        m = len(y)
        if m < 15 or m > self.L:
            return None
        x = np.linspace(-1.0, 1.0, m)
        vander = np.vander(x, N=min(deg + 1, m - 2))
        q, _ = np.linalg.qr(vander)
        y_proj = y - q @ (q.T @ y)
        yn = float(np.linalg.norm(y_proj))
        if yn < 1e-8:
            return None
        y_unit = y_proj / yn

        num = np.abs(self._xcorr_batch(y_unit))
        win_sq = self.csq[:, m:] - self.csq[:, : self.L - m + 1]
        proj_sq = np.zeros_like(win_sq)
        for d in range(q.shape[1]):
            c_d = self._xcorr_batch(q[:, d])
            proj_sq += c_d * c_d
        denom_sq = np.maximum(win_sq - proj_sq, 0.0)
        valid = denom_sq > 1e-12
        corrs = np.zeros_like(num)
        corrs[valid] = num[valid] / np.sqrt(denom_sq[valid])

        flat_idx = int(np.argmax(corrs))
        s_idx, offset = divmod(flat_idx, corrs.shape[1])
        best_r = float(corrs[s_idx, offset])
        if best_r >= threshold:
            return (self.names[s_idx], best_r, int(offset))
        return None

    def match_topk(self, y: np.ndarray, deg: int, k: int = 8) -> list[tuple[str, float, int]]:
        """返回 top-k 个 (stream_name, 相关系数, offset)，用于「seed 区分度」检验。

        与 match 相同的去趋势相关计算，但返回前 k 名而非仅最高一名。
        这是「正确 seed vs 错误 seed 数量级断层」检测（ETH 核心信号）的地基：
        真实数据对任意 seed 都无显著区分；而伪造数据对正确 seed 的 r 会明显领先次优 seed。
        """
        m = len(y)
        if m < 15 or m > self.L:
            return []
        x = np.linspace(-1.0, 1.0, m)
        vander = np.vander(x, N=min(deg + 1, m - 2))
        q, _ = np.linalg.qr(vander)
        y_proj = y - q @ (q.T @ y)
        yn = float(np.linalg.norm(y_proj))
        if yn < 1e-8:
            return []
        y_unit = y_proj / yn

        num = np.abs(self._xcorr_batch(y_unit))
        win_sq = self.csq[:, m:] - self.csq[:, : self.L - m + 1]
        proj_sq = np.zeros_like(win_sq)
        for d in range(q.shape[1]):
            c_d = self._xcorr_batch(q[:, d])
            proj_sq += c_d * c_d
        denom_sq = np.maximum(win_sq - proj_sq, 0.0)
        valid = denom_sq > 1e-12
        corrs = np.zeros_like(num)
        corrs[valid] = num[valid] / np.sqrt(denom_sq[valid])

        flat = corrs.ravel()
        # 取 top-k（排除同一 seed 的相邻 offset 重复计名）
        top_idx = np.argsort(flat)[::-1]
        out: list[tuple[str, float, int]] = []
        seen_names: set[str] = set()
        for fi in top_idx:
            s_idx, off = divmod(int(fi), corrs.shape[1])
            name = self.names[s_idx]
            base = name.split("[")[0]  # 去掉 MA/Gauss 平滑后缀，同一 seed 只算一次
            if base in seen_names:
                continue
            seen_names.add(base)
            out.append((name, float(flat[fi]), int(off)))
            if len(out) >= k:
                break
        return out


_CACHED_BANKS: tuple[FastPRNGBank, FastPRNGBank] | None = None


def _get_prng_banks() -> tuple[FastPRNGBank, FastPRNGBank]:
    """懒加载并缓存 PRNG 原始流库（NumPy + Python stdlib random）及卷积平滑流库。"""
    global _CACHED_BANKS
    if _CACHED_BANKS is not None:
        return _CACHED_BANKS

    raw_names: list[str] = []
    raw_rows: list[np.ndarray] = []
    sm_names: list[str] = []
    sm_rows: list[np.ndarray] = []

    for seed in TOP_SEEDS + EXTRA_SEEDS:
        rs = np.random.RandomState(seed)
        s_randn = rs.randn(STREAM_LEN)
        raw_names.append(f"np.random.seed({seed}):randn")
        raw_rows.append(s_randn)

        rs = np.random.RandomState(seed)
        raw_names.append(f"np.random.seed({seed}):rand")
        raw_rows.append(rs.rand(STREAM_LEN))

        rng = np.random.default_rng(seed)
        s_norm = rng.standard_normal(STREAM_LEN)
        raw_names.append(f"default_rng({seed}):normal")
        raw_rows.append(s_norm)

        rng = np.random.default_rng(seed)
        raw_names.append(f"default_rng({seed}):random")
        raw_rows.append(rng.random(STREAM_LEN))

        if seed in TOP_SEEDS:
            # Python 标准库 random.Random(seed)
            pr = py_random.Random(seed)
            raw_names.append(f"random.seed({seed}):random")
            raw_rows.append(np.array([pr.random() for _ in range(STREAM_LEN)], dtype=float))

            pr = py_random.Random(seed)
            raw_names.append(f"random.seed({seed}):gauss")
            raw_rows.append(np.array([pr.gauss(0.0, 1.0) for _ in range(STREAM_LEN)], dtype=float))

            for base_name, arr in (
                (f"np.random.seed({seed}):randn", s_randn),
                (f"default_rng({seed}):normal", s_norm),
            ):
                for k in (3, 5, 7):
                    sm_names.append(f"{base_name}[MA-{k}]")
                    sm_rows.append(_moving_avg(arr, k))
                for sigma in (1.0, 1.5, 2.0):
                    sm_names.append(f"{base_name}[Gauss-{sigma}]")
                    sm_rows.append(gaussian_filter1d(arr, sigma=sigma))

    _CACHED_BANKS = (
        FastPRNGBank(raw_names, np.vstack(raw_rows)),
        FastPRNGBank(sm_names, np.vstack(sm_rows)),
    )
    return _CACHED_BANKS


def _exp_envelope_whiten(y: np.ndarray) -> np.ndarray | None:
    """
    针对衰减/增长型异方差噪声（如 IBEC-MVC 的 exp(-t/tau)*randn），
    用 7 次正交多项式扣除平滑趋势后，拟合对数幅度斜率并反除指数包络，恢复平稳白噪声。
    """
    n = len(y)
    if n < 35:
        return None
    x = np.linspace(-1.0, 1.0, n)
    q, _ = np.linalg.qr(np.vander(x, N=min(8, n - 5)))
    res = y - q @ (q.T @ y)
    if float(np.std(res)) < 1e-8:
        return None
    t = np.arange(n, dtype=float)
    log_amp = np.log(np.abs(res) + float(np.std(res)) * 1e-4)
    slope, _ = np.polyfit(t, log_amp, 1)
    env = np.exp(slope * t)
    env_ratio = float(max(env[0], env[-1]) / max(min(env[0], env[-1]), 1e-12))
    # 仅在振幅发生 >= 2.2 倍单调衰减或增长时启用白化
    if env_ratio < 2.2:
        return None
    return res / env


def match_prng_curve(
    y: np.ndarray,
    raw_bank: FastPRNGBank,
    smooth_bank: FastPRNGBank,
    is_trend_free_diff: bool = False,
) -> tuple[str, float, int] | None:
    """
    四阶段 PRNG 指纹匹配：
    1. 正交多项式子空间去趋势后匹配原始白噪声流（deg=0/3/5）
    2. 指数包络白化匹配（捕获 IBEC-MVC 衰减噪声 exp(-t/tau)*randn）
    3. 逆 EMA / AR(1) 白化（alpha in {1.0..0.2}，捕获 BRIDGE、ENGRAM、Ranker）
    4. 卷积平滑 PRNG 流匹配（MA-3/5/7, Gauss-1.0/1.5/2.0，捕获 Agent-Reflex）
    """
    n = len(y)
    if n < 15 or n > 500:
        return None

    deg = 0 if is_trend_free_diff else 3
    thresh_raw = 0.92 if n >= 30 else 0.95

    # Stage 1: 直接匹配
    m = raw_bank.match(y, deg=deg, threshold=thresh_raw)
    if m:
        return m
    if not is_trend_free_diff and n >= 45:
        m = raw_bank.match(y, deg=5, threshold=0.93)
        if m:
            return m

    # Stage 2: 指数包络白化（衰减噪声）
    if not is_trend_free_diff:
        whitened = _exp_envelope_whiten(y)
        if whitened is not None:
            m = raw_bank.match(whitened, deg=0, threshold=0.91 if n >= 60 else 0.94)
            if m:
                return (f"{m[0]} (decay-whitened)", m[1], m[2])

    # Stage 3: 逆 EMA / AR(1) 白化
    for alpha in (1.0, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        dy = y[1:] - alpha * y[:-1]
        if len(dy) >= 15:
            t_dy = 0.92 if len(dy) >= 30 else 0.95
            m = raw_bank.match(dy, deg=0 if is_trend_free_diff else 1, threshold=t_dy)
            if m:
                tag = "cumsum" if alpha == 1.0 else f"EMA-{alpha}"
                return (f"{m[0]} ({tag})", m[1], m[2])

    # Stage 3b（新增）: 二阶差分白化（还原 double-cumsum / running-sum 噪声）
    # ETH ENGRAM 案例：piecewise-linear trend + 0.05 * running-sum(seed stream)
    # 即二阶差分会还原出底层白噪声（实测 bkwlR0ND2g 二阶差分 r=0.9933）
    if n >= 22 and not is_trend_free_diff:
        d2 = np.diff(y, n=2)
        if len(d2) >= 15:
            t_d2 = 0.92 if len(d2) >= 30 else 0.95
            m = raw_bank.match(d2, deg=0, threshold=t_d2)
            if m:
                return (f"{m[0]} (2nd-diff/double-cumsum)", m[1], m[2])

    # Stage 4: 卷积平滑库
    thresh_smooth = 0.955 if n >= 40 else 0.975
    m = smooth_bank.match(y, deg=deg, threshold=thresh_smooth)
    if m:
        return m
    if not is_trend_free_diff and n >= 60:
        m = smooth_bank.match(y, deg=5, threshold=0.96)
        if m:
            return m

    # Stage 5（新增）: 「弱匹配 + 高区分度」兜底 —— ETH 核心信号
    # 当曲线经过额外平滑/变换导致最高相关未达主阈值（0.92），但
    # 「最优 seed 明显领先次优 seed」（gap 显著），仍判为疑似伪造。
    # 真实数据对任意 seed 的 r 都在同一噪声水平、无区分度；
    # 而伪造数据对正确 seed 的 r 会形成一个孤立尖峰。
    top = raw_bank.match_topk(y, deg=deg, k=5)
    if len(top) >= 2:
        r1, r2 = top[0][1], top[1][1]
        gap = r1 - r2
        # 弱阈值 + 强区分度：top1 至少 0.78，且比 top2 领先 >= 0.05
        if r1 >= 0.78 and gap >= 0.05:
            return (f"{top[0][0]} (weak-discriminative r1={r1:.3f} gap={gap:.3f})", r1, top[0][2])

    return None


def _check_flat_linspace_tail(y: np.ndarray) -> tuple[bool, float]:
    """多窗口检测曲线末尾是否存在异常完美的等差直线段（覆盖后 15% / 25% / 35% 尾段）。"""
    n = len(y)
    if n < 20:
        return False, 0.0
    overall_std = float(np.std(np.diff(y)))
    if overall_std < 1e-6:
        return False, 0.0
    for frac in (0.35, 0.25, 0.15):
        start = int(n * (1.0 - frac))
        tail = y[start:]
        if len(tail) < 8:
            continue
        d1 = np.diff(tail)
        d2 = np.diff(d1)
        if float(np.max(np.abs(d2))) < overall_std * 1e-4 and float(np.std(d1)) < overall_std * 1e-4:
            return True, frac
    return False, 0.0


def _quantize_color(col: tuple | list | None) -> tuple[int, int, int]:
    if not col:
        return (0, 0, 0)
    if len(col) == 1:
        v = int(round(float(col[0]) * 255 / 16)) * 16
        return (v, v, v)
    if len(col) >= 3:
        return (
            int(round(float(col[0]) * 255 / 16)) * 16,
            int(round(float(col[1]) * 255 / 16)) * 16,
            int(round(float(col[2]) * 255 / 16)) * 16,
        )
    return (0, 0, 0)


def _flush_polyline(
    pts: list[tuple[float, float]],
    page_idx: int,
    width: float,
    opacity: float,
    color: tuple[int, int, int],
    out: list[VectorCurve],
) -> None:
    if len(pts) < 15:
        return
    arr = np.array(pts, dtype=float)
    xs, ys = arr[:, 0], -arr[:, 1]
    dx = np.diff(xs)
    if np.mean(dx <= 1e-4) > 0.92 and (xs[0] - xs[-1]) > 20.0:
        xs, ys = xs[::-1], ys[::-1]
        dx = np.diff(xs)
    if np.mean(dx >= -1e-4) > 0.92 and (xs[-1] - xs[0]) > 20.0 and np.std(ys) > 0.5:
        out.append(
            VectorCurve(
                page_idx=page_idx,
                width=width,
                opacity=opacity,
                color=color,
                xs=xs,
                ys=ys,
            )
        )


def _try_parse_shaded_band(
    drawing: dict, page_idx: int, out_bands: list[ShadedBand]
) -> None:
    """尝试把 plt.fill_between 生成的闭合填充多边形还原为 (xs, half_widths, center_ys)。"""
    if drawing.get("fill") is None:
        return
    items = drawing.get("items", [])
    pts: list[tuple[float, float]] = []
    for item in items:
        if item[0] == "l":
            p1, p2 = item[1], item[2]
            if not pts:
                pts.append((p1.x, p1.y))
            pts.append((p2.x, p2.y))
    if len(pts) < 36:
        return
    arr = np.array(pts, dtype=float)
    xs, ys = arr[:, 0], -arr[:, 1]
    # 寻找折返点（x 达到极大或极小处）
    x_max_idx = int(np.argmax(xs))
    x_min_idx = int(np.argmin(xs))
    if abs(x_max_idx - x_min_idx) < 15:
        return
    # 常见 fill_between 顺序：前一半 x 递增，后一半 x 递减回到起点
    lo, hi = min(x_min_idx, x_max_idx), max(x_min_idx, x_max_idx)
    seg1_x, seg1_y = xs[lo : hi + 1], ys[lo : hi + 1]
    seg2_x = np.concatenate([xs[hi:], xs[: lo + 1]])[::-1]
    seg2_y = np.concatenate([ys[hi:], ys[: lo + 1]])[::-1]
    if len(seg1_x) < 15 or len(seg2_x) < 15:
        return
    if (seg1_x[-1] - seg1_x[0]) < 20.0:
        return
    # 确保两段 x 单调递增
    if np.mean(np.diff(seg1_x) >= -1e-3) < 0.90 or np.mean(np.diff(seg2_x) >= -1e-3) < 0.90:
        return
    grid = np.linspace(max(seg1_x[0], seg2_x[0]), min(seg1_x[-1], seg2_x[-1]), min(len(seg1_x), 80))
    if len(grid) < 15:
        return
    y1 = np.interp(grid, seg1_x, seg1_y)
    y2 = np.interp(grid, seg2_x, seg2_y)
    hw = np.abs(y1 - y2) * 0.5
    if float(np.mean(hw)) < 0.5:
        return
    out_bands.append(
        ShadedBand(
            page_idx=page_idx,
            color=_quantize_color(drawing.get("fill")),
            xs=grid,
            half_widths=hw,
            center_ys=0.5 * (y1 + y2),
        )
    )


def _extract_pdf_vectors(
    pdf_path: Path,
) -> tuple[list[VectorCurve], list[ScatterSeries], list[ShadedBand], bool]:
    """
    一次性提取 PDF 全部矢量取证基元：
    1. 折线曲线 (VectorCurve)
    2. 散点图标记序列 (ScatterSeries)
    3. 误差阴影带多边形 (ShadedBand)
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [], [], [], False

    curves: list[VectorCurve] = []
    bands: list[ShadedBand] = []
    # 按 (page_idx, color) 收集小面积闭合散点中心 (x, y)
    raw_dots: dict[tuple[int, tuple[int, int, int]], list[tuple[float, float]]] = {}

    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return curves, [], bands, True

    for page_idx, page in enumerate(doc, start=1):
        for drawing in page.get_drawings():
            rect = drawing.get("rect")
            # A. 小尺寸矢量标记点（典型散点直径 1.5 ~ 12 pt，近似方形/圆形）
            if rect is not None:
                rw, rh = abs(rect.x1 - rect.x0), abs(rect.y1 - rect.y0)
                if 1.0 <= rw <= 12.0 and 1.0 <= rh <= 12.0 and 0.6 <= (rw / max(rh, 1e-6)) <= 1.65:
                    col_raw = drawing.get("fill") or drawing.get("color")
                    if col_raw is not None:
                        cx = 0.5 * (rect.x0 + rect.x1)
                        cy = -0.5 * (rect.y0 + rect.y1)
                        raw_dots.setdefault((page_idx, _quantize_color(col_raw)), []).append((cx, cy))
                    continue

            # B. 误差阴影带多边形
            if drawing.get("fill") is not None and drawing.get("color") is None:
                _try_parse_shaded_band(drawing, page_idx, bands)
                continue

            # C. 折线曲线
            if drawing.get("color") is None:
                continue
            width = float(drawing.get("width") or 1.0)
            opacity = float(
                drawing.get("stroke_opacity") if drawing.get("stroke_opacity") is not None else 1.0
            )
            color = _quantize_color(drawing.get("color"))

            pts: list[tuple[float, float]] = []
            for item in drawing.get("items", []):
                kind = item[0]
                if kind == "l":
                    p1, p2 = item[1], item[2]
                    if pts and (abs(pts[-1][0] - p1.x) > 0.5 or abs(pts[-1][1] - p1.y) > 0.5):
                        _flush_polyline(pts, page_idx, width, opacity, color, curves)
                        pts = []
                    if not pts:
                        pts.append((p1.x, p1.y))
                    pts.append((p2.x, p2.y))
                elif kind == "c":
                    p1, p2 = item[1], item[4]
                    if pts and (abs(pts[-1][0] - p1.x) > 0.5 or abs(pts[-1][1] - p1.y) > 0.5):
                        _flush_polyline(pts, page_idx, width, opacity, color, curves)
                        pts = []
                    if not pts:
                        pts.append((p1.x, p1.y))
                    pts.append((p2.x, p2.y))
            _flush_polyline(pts, page_idx, width, opacity, color, curves)

    doc.close()

    scatters: list[ScatterSeries] = []
    for (page_idx, color), pts in raw_dots.items():
        if len(pts) < 20 or len(pts) > 1000:
            continue
        arr = np.array(pts, dtype=float)
        # 剔除完全重合的重复标记（如既描边又填充导致重复计数）
        dedup = [arr[0]]
        for p in arr[1:]:
            if abs(p[0] - dedup[-1][0]) > 1e-3 or abs(p[1] - dedup[-1][1]) > 1e-3:
                dedup.append(p)
        arr = np.array(dedup, dtype=float)
        if len(arr) >= 20 and (float(np.ptp(arr[:, 0])) > 15.0 or float(np.ptp(arr[:, 1])) > 15.0):
            scatters.append(ScatterSeries(page_idx=page_idx, color=color, xs=arr[:, 0], ys=arr[:, 1]))

    return curves, scatters, bands, True


def analyze_scatter_series(
    pdf_name: str,
    scatters: list[ScatterSeries],
    raw_bank: FastPRNGBank,
    smooth_bank: FastPRNGBank,
) -> list[Finding]:
    """
    散点图取证（精准覆盖 AIS-Bench #39831 与 TRIAGE #40652 Panel b）：
    1. 跨颜色系列 Shared-X 异常检测（零种子依赖）：两组独立颜色散点在绘制顺序上逐点 X 完全相同；
    2. 散点 X/Y 坐标 PRNG 爆破（包含 rand / randn 以及 log(y) 的 lognormal 检测）。
    """
    findings: list[Finding] = []
    by_page: dict[int, list[ScatterSeries]] = {}
    for s in scatters:
        by_page.setdefault(s.page_idx, []).append(s)

    for page_idx, grp in by_page.items():
        # 1. Shared-X 检测
        flagged_shared = False
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                sa, sb = grp[i], grp[j]
                if len(sa.xs) == len(sb.xs) and len(sa.xs) >= 25 and sa.color != sb.color:
                    # 排除网格对齐的规则离散 X（例如每个 X 重复很多次）
                    uniq_ratio = len(np.unique(np.round(sa.xs, 2))) / len(sa.xs)
                    if uniq_ratio < 0.7:
                        continue
                    x_span = max(float(np.ptp(sa.xs)), 1e-6)
                    if float(np.max(np.abs(sa.xs - sb.xs))) / x_span < 1e-4:
                        findings.append(
                            Finding(
                                category="scatter_forensics",
                                severity=Severity.HIGH,
                                title="散点图中两组独立颜色系列的 X 轴坐标逐点完全一致（高度疑似共享随机数组合成）",
                                location=f"{pdf_name} (第 {page_idx} 页, RGB={sa.color} vs {sb.color})",
                                evidence=(
                                    f"两组各有 {len(sa.xs)} 个非均匀散点，按绘制顺序逐对 X 坐标最大偏差小于 0.01%。"
                                ),
                                suggestion="检查是否用同一个随机数数组 `x = np.random.rand(N)` 同时画了两组方法（典型如 AIS-Bench 模式）。",
                            )
                        )
                        flagged_shared = True
                        break
            if flagged_shared:
                break

        # 2. 散点 X / Y / log(Y) PRNG 爆破
        flagged_prng = False
        for s in grp:
            if flagged_prng or len(s.xs) > 450:
                continue
            # 2a. 直接检验 X 序列（如 0.5 + 0.48 * rand(150)）
            if float(np.std(s.xs)) > 1.0:
                m_x = raw_bank.match(s.xs, deg=0, threshold=0.95 if len(s.xs) < 60 else 0.93)
                if m_x:
                    findings.append(
                        Finding(
                            category="scatter_forensics",
                            severity=Severity.HIGH,
                            title="散点图 X 坐标绘制序列精确命中伪随机数流",
                            location=f"{pdf_name} (第 {page_idx} 页, RGB={s.color})",
                            evidence=f"{len(s.xs)} 个散点 X 序列匹配 `{m_x[0]}` (offset={m_x[2]}, r={m_x[1]:.5f})。",
                            suggestion="立即向学生核实该散点图的原始数据来源。",
                        )
                    )
                    flagged_prng = True
                    continue

            # 2b. 检验 Y 序列（若 X 单调或散点有线性趋势，扣除关于 X 的线性趋势后再查）
            if float(np.std(s.ys)) > 1.0:
                coef = np.polyfit(s.xs, s.ys, deg=1) if float(np.std(s.xs)) > 1e-3 else [0.0, float(np.mean(s.ys))]
                y_res = s.ys - np.polyval(coef, s.xs)
                m_y = raw_bank.match(y_res, deg=0, threshold=0.95 if len(s.ys) < 60 else 0.93)
                if m_y:
                    findings.append(
                        Finding(
                            category="scatter_forensics",
                            severity=Severity.HIGH,
                            title="散点图 Y 坐标残差精确命中伪随机数流",
                            location=f"{pdf_name} (第 {page_idx} 页, RGB={s.color})",
                            evidence=f"{len(s.ys)} 个散点 Y 残差匹配 `{m_y[0]}` (offset={m_y[2]}, r={m_y[1]:.5f})。",
                            suggestion="立即向学生核实该散点图的原始数据来源。",
                        )
                    )
                    flagged_prng = True
                    continue

                # 2c. 对数正态分布 (rng.lognormal) 检测：若 Y 严格大于基线，取 log 后匹配 normal 流
                y_shift = s.ys - float(np.min(s.ys))
                # 兼容坐标轴原点偏移：测试 y 本身（若全正）以及相对最小值的偏移
                if float(np.min(s.ys)) > 0.0:
                    log_y = np.log(s.ys)
                    m_ln = raw_bank.match(log_y, deg=0, threshold=0.95 if len(s.ys) < 60 else 0.93)
                    if m_ln:
                        findings.append(
                            Finding(
                                category="scatter_forensics",
                                severity=Severity.HIGH,
                                title="散点图对数坐标 log(Y) 精确命中正态伪随机数流（疑似 rng.lognormal 合成）",
                                location=f"{pdf_name} (第 {page_idx} 页, RGB={s.color})",
                                evidence=f"{len(s.ys)} 个散点 log(Y) 匹配 `{m_ln[0]}` (offset={m_ln[2]}, r={m_ln[1]:.5f})。",
                                suggestion="检查是否用 `rng.lognormal` 强行拟合中位数生成伪造散点（如 TRIAGE 模式）。",
                            )
                        )
                        flagged_prng = True
                        continue

    return findings


def analyze_shaded_bands(pdf_name: str, bands: list[ShadedBand]) -> list[Finding]:
    """检测误差阴影带（fill_between）是否存在全曲线恒定不变的虚假 ±std 带宽（如 GreenVNF）。"""
    findings: list[Finding] = []
    flagged_pages: set[int] = set()
    for b in bands:
        if b.page_idx in flagged_pages or len(b.half_widths) < 20:
            continue
        # 去掉首尾 2 个端点以防裁剪误差
        hw = b.half_widths[2:-2]
        mean_hw = float(np.mean(hw))
        if mean_hw < 1.0:
            continue
        cv = float(np.std(hw)) / mean_hw
        # 正常实验曲线随训练推进，方差带宽度会自然变化（CV 通常 > 0.08）；
        # 若整条曲线误差带宽度变异系数 < 0.004，说明直接加了固定常数 ±c
        if cv < 0.004 and float(np.ptp(b.center_ys)) > 8.0:
            findings.append(
                Finding(
                    category="band_forensics",
                    severity=Severity.MEDIUM,
                    title="误差阴影带宽度在全曲线范围内呈异常恒定常数（疑似伪造 ±std）",
                    location=f"{pdf_name} (第 {b.page_idx} 页, RGB={b.color})",
                    evidence=(
                        f"阴影带平均半宽 {mean_hw:.2f} pt，但沿 X 轴 {len(hw)} 个采样点的"
                        f"带宽变异系数 CV 仅为 {cv:.5f}（小于 0.4%）。"
                    ),
                    suggestion="核查该阴影带是否为真实多次运行标准差/置信区间，还是直接用 `y ± const` 硬编码画出。",
                )
            )
            flagged_pages.add(b.page_idx)
    return findings


def _curve_detrended_fingerprint(ys: np.ndarray, grid_len: int = 64) -> np.ndarray | None:
    """将任意长度曲线重采样至统一网格并扣除 3 次平滑趋势，生成对线性缩放 a*y+b 不变的单位指纹。"""
    if len(ys) < 15:
        return None
    if len(ys) != grid_len:
        x_old = np.linspace(0.0, 1.0, len(ys))
        x_new = np.linspace(0.0, 1.0, grid_len)
        y_resamp = np.interp(x_new, x_old, ys)
    else:
        y_resamp = ys.astype(float)
    x = np.linspace(-1.0, 1.0, grid_len)
    q, _ = np.linalg.qr(np.vander(x, N=4))
    r = y_resamp - q @ (q.T @ y_resamp)
    rn = float(np.linalg.norm(r))
    if rn < 1e-6:
        return None
    # 排除无噪声纯光滑理论曲线（二阶差分能量过低会导致不同光滑曲线互相撞车）
    roughness = float(np.linalg.norm(np.diff(r, n=2))) / rn
    if roughness < 0.15:
        return None
    return r / rn


def analyze_intra_paper_copies(pdf_name: str, curves: list[VectorCurve]) -> list[Finding]:
    """
    篇内跨子图/跨方法曲线复刻与线性缩放检测（零种子依赖）：
    拦截 BRIDGE 的“不同数据集子图复用相同噪声块”以及“复制曲线乘以系数冒充新方法”。
    """
    findings: list[Finding] = []
    fps: list[tuple[VectorCurve, np.ndarray]] = []
    for c in curves:
        fp = _curve_detrended_fingerprint(c.ys)
        if fp is not None:
            fps.append((c, fp))

    if len(fps) < 2:
        return findings

    reported_pairs: set[tuple[int, int]] = set()
    for i in range(len(fps)):
        ca, fa = fps[i]
        for j in range(i + 1, len(fps)):
            cb, fb = fps[j]
            # 同页同轴同色多半是粗线/细线或重复描边，跳过
            same_axes = (
                ca.page_idx == cb.page_idx
                and abs(ca.xs[0] - cb.xs[0]) < 8.0
                and abs(ca.xs[-1] - cb.xs[-1]) < 8.0
            )
            if same_axes and ca.color == cb.color:
                continue
            r = float(abs(np.dot(fa, fb)))
            if r >= 0.965:
                pair_key = (min(ca.page_idx, cb.page_idx), max(ca.page_idx, cb.page_idx))
                if pair_key in reported_pairs:
                    continue
                scope = "同页不同方法/子图" if ca.page_idx == cb.page_idx else f"第 {ca.page_idx} 页 vs 第 {cb.page_idx} 页"
                findings.append(
                    Finding(
                        category="copied_curve",
                        severity=Severity.HIGH,
                        title=f"篇内检测到高度一致的跨图/跨方法曲线波动指纹（{scope}）",
                        location=f"{pdf_name} (p.{ca.page_idx} vs p.{cb.page_idx})",
                        evidence=(
                            f"两条曲线（点数 {len(ca.ys)} / {len(cb.ys)}）去趋势残差相关系数高达 r={r:.5f}"
                            f"（对任意平移和比例缩放 a*y+b 完全不变）。"
                        ),
                        suggestion="核查是否在不同数据集/方法上复用了同一条曲线、缩放拷贝，或在多个子图重置了同一随机种子。",
                    )
                )
                reported_pairs.add(pair_key)
                if len(findings) >= 6:
                    return findings
    return findings


def analyze_curve_groups(
    pdf_name: str,
    curves: list[VectorCurve],
    raw_bank: FastPRNGBank,
    smooth_bank: FastPRNGBank,
) -> list[Finding]:
    """按 (页码, X 轴区间, RGB 颜色) 分组：Mean-vs-Runs 验算 + 无趋势差分 PRNG 爆破。"""
    findings: list[Finding] = []
    groups: dict[tuple, list[VectorCurve]] = {}
    for c in curves:
        key = (c.page_idx, len(c.xs), round(c.xs[0] / 6), round(c.xs[-1] / 6), c.color)
        groups.setdefault(key, []).append(c)

    flagged_pages_mean: set[int] = set()
    flagged_pages_diff_prng: set[int] = set()

    for (page_idx, n_pts, _, _, color), grp in groups.items():
        if len(grp) < 3:
            continue

        scores = [c.width * (0.3 + 0.7 * c.opacity) for c in grp]
        max_s, min_s = max(scores), min(scores)
        if max_s <= min_s * 1.18:
            continue

        bolds = [c for c, s in zip(grp, scores) if s >= max_s * 0.92]
        faints = [c for c, s in zip(grp, scores) if s <= min_s * 1.12]
        if len(bolds) != 1 or not (2 <= len(faints) <= 12):
            continue

        bold = bolds[0]
        faint_ys = np.vstack([f.ys for f in faints])
        true_mean = np.mean(faint_ys, axis=0)
        faint_std = np.std(faint_ys, axis=0)

        rms_diff = float(np.sqrt(np.mean((bold.ys - true_mean) ** 2)))
        rms_spread = float(np.sqrt(np.mean(faint_std ** 2)))
        y_span = max(float(np.ptp(bold.ys)), 1e-6)
        rel_mae = float(np.mean(np.abs(bold.ys - true_mean))) / y_span
        spread_ratio = rms_diff / max(rms_spread, 1e-8)

        if rms_diff > 0.15 and spread_ratio > 0.25 and page_idx not in flagged_pages_mean:
            bold_rough = float(np.std(np.diff(bold.ys, n=2)))
            mean_rough = float(np.std(np.diff(true_mean, n=2)))
            is_just_smoother = bold_rough < mean_rough * 0.45
            sev = Severity.MEDIUM if is_just_smoother else Severity.HIGH
            note = (
                "（粗线明显更平滑，请核实是否对均值做了额外平滑；否则疑似伪造）"
                if is_just_smoother
                else "（粗线与细线具有同量级高频波动但互不平均，极高概率是先画均值再加噪伪造单次运行）"
            )
            findings.append(
                Finding(
                    category="vector_prng",
                    severity=sev,
                    title="同色粗均值曲线与细运行曲线的算术平均严重不符",
                    location=f"{pdf_name} (第 {page_idx} 页, RGB={color})",
                    evidence=(
                        f"1 条主线 (w={bold.width:.2f}, alpha={bold.opacity:.2f}) 与 "
                        f"{len(faints)} 条细/淡线 ({n_pts} 点)，偏离细线算术均值达 "
                        f"rms={rms_diff:.2f} pt, spread_ratio={spread_ratio:.2f}"
                        f"（占 seed 标准差 {spread_ratio * 100:.0f}%，相对误差 {rel_mae * 100:.2f}%）{note}"
                    ),
                    suggestion="立即向学生索要该图所有 seed 的原始训练日志与绘图脚本。",
                )
            )
            flagged_pages_mean.add(page_idx)

        if page_idx not in flagged_pages_diff_prng:
            for f_idx, f_curve in enumerate(faints):
                diff_sig = f_curve.ys - bold.ys
                m = match_prng_curve(diff_sig, raw_bank, smooth_bank, is_trend_free_diff=True)
                if m:
                    stream_name, corr, offset = m
                    findings.append(
                        Finding(
                            category="vector_prng",
                            severity=Severity.HIGH,
                            title="多 Seed 曲线差分（细线 - 粗线）精确命中伪随机数流（铁证：合成假运行曲线）",
                            location=f"{pdf_name} (第 {page_idx} 页, RGB={color}, 细线 #{f_idx + 1})",
                            evidence=(
                                f"差分序列长度 {n_pts} 点，精确匹配 `{stream_name}` "
                                f"(offset={offset}, 相关系数 r={corr:.5f})。"
                            ),
                            suggestion="该图的单次运行曲线确定由伪随机数脚本合成，请立刻撤换占位图。",
                        )
                    )
                    flagged_pages_diff_prng.add(page_idx)
                    break

    return findings


def _extract_tikz_series(tex_path: Path) -> list[tuple[int, np.ndarray]]:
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
) -> tuple[list[Finding], int, int, int, int]:
    """
    全量矢量取证，返回 (findings, pdf_count, curves_count, scatters_count, bands_count)。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    raw_bank, smooth_bank = _get_prng_banks()
    pdf_files = list(workspace.rglob("*.pdf"))
    total_curves = 0
    total_scatters = 0
    total_bands = 0
    warned_missing_fitz = False

    for pdf_path in pdf_files:
        rel = str(pdf_path.relative_to(workspace))
        if cfg.is_ignored(rel) or cfg.is_schematic(rel):
            continue

        curves, scatters, bands, has_fitz = _extract_pdf_vectors(pdf_path)
        if not has_fitz:
            if not warned_missing_fitz:
                findings.append(
                    Finding(
                        category="environment",
                        severity=Severity.HIGH,
                        title="缺少 PyMuPDF (fitz) 依赖，未能执行 PDF 矢量曲线取证！",
                        location=rel,
                        evidence="import fitz 失败，无法提取 PDF 底层矢量坐标。",
                        suggestion="请先执行 `pip install pymupdf` 后重新运行 `paper-audit`。",
                    )
                )
                warned_missing_fitz = True
            continue

        total_curves += len(curves)
        total_scatters += len(scatters)
        total_bands += len(bands)

        # 1. 多线同色分组取证（Mean-vs-Runs + 差分 PRNG）
        findings.extend(analyze_curve_groups(rel, curves, raw_bank, smooth_bank))
        # 2. 散点图取证（Shared-X + rand/randn/lognormal）
        findings.extend(analyze_scatter_series(rel, scatters, raw_bank, smooth_bank))
        # 3. 误差阴影带取证（恒定虚假 std 带）
        findings.extend(analyze_shaded_bands(rel, bands))
        # 4. 篇内跨图/跨方法曲线复刻与线性缩放检测
        findings.extend(analyze_intra_paper_copies(rel, curves))
        # 4b. PDF 内嵌位图取证（覆盖纯位图论文：位图重复复用 + 曲线异常平滑）
        try:
            from .pdf_bitmap_forensics import analyze_pdf_bitmaps

            findings.extend(analyze_pdf_bitmaps(pdf_path, cfg))
        except Exception:
            pass

        # 5. 逐曲线 PRNG 与 linspace 尾段检测
        flagged_prng_pages: set[int] = set()
        flagged_tail_pages: set[int] = set()
        for c in curves:
            if c.page_idx not in flagged_prng_pages:
                match = match_prng_curve(c.ys, raw_bank, smooth_bank, is_trend_free_diff=False)
                if match:
                    stream_name, corr, offset = match
                    findings.append(
                        Finding(
                            category="vector_prng",
                            severity=Severity.HIGH,
                            title="矢量曲线残差命中常见伪随机数流（高度疑似 AI/脚本合成占位图）",
                            location=f"{rel} (第 {c.page_idx} 页)",
                            evidence=(
                                f"曲线长度 {len(c.ys)} 点，匹配 `{stream_name}` "
                                f"(offset={offset}, 相关系数 r={corr:.5f})。"
                            ),
                            suggestion="立即向学生索要该图对应的原始实验数据文件与完整绘图脚本，确认是否误留占位图。",
                        )
                    )
                    flagged_prng_pages.add(c.page_idx)

            if c.page_idx not in flagged_tail_pages:
                is_flat, frac = _check_flat_linspace_tail(c.ys)
                if is_flat:
                    findings.append(
                        Finding(
                            category="vector_prng",
                            severity=Severity.MEDIUM,
                            title="矢量曲线末尾出现异常完美的等差直线段",
                            location=f"{rel} (第 {c.page_idx} 页)",
                            evidence=f"曲线后 {int(frac * 100)}% 区间（共 {len(c.ys)} 点）二阶差分几乎严格为零。",
                            suggestion="检查是否使用了 `np.linspace` 补齐未跑完的后期 epoch。",
                        )
                    )
                    flagged_tail_pages.add(c.page_idx)

        # 5b. 生成代码反解（ETH Random Numbers 核心信号：seed 数量级断层 / 圆参数 / 连续区块）
        try:
            from .generation_pattern import (
                detect_consecutive_block_reuse,
                detect_round_params,
                detect_seed_order_gap,
            )

            findings.extend(detect_seed_order_gap(rel, curves, raw_bank))
            findings.extend(detect_round_params(rel, curves))
            findings.extend(detect_consecutive_block_reuse(rel, curves, raw_bank))
        except Exception:
            pass

    # 6. TikZ / PGFPlots 源码
    for tex_path in workspace.rglob("*.tex"):
        rel = str(tex_path.relative_to(workspace))
        if cfg.is_ignored(rel) or cfg.is_schematic(rel):
            continue
        for line_no, ys in _extract_tikz_series(tex_path):
            total_curves += 1
            match = match_prng_curve(ys, raw_bank, smooth_bank, is_trend_free_diff=False)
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

    return findings, len(pdf_files), total_curves, total_scatters, total_bands


def analyze_corpus_pdfs(pdf_dir: Path, threshold: float = 0.97, cfg=None) -> list[Finding]:
    """
    跨论文 PDF 语料库扫描（覆盖 ETH 的 Copied Curves 与 Duplicated / Sibling Submissions）：
    为目录内所有 PDF 的矢量曲线计算线性缩放不变指纹，批量检出跨论文曲线抄袭或共享实验图。
    """
    pdf_files = sorted(pdf_dir.rglob("*.pdf"))
    entries: list[tuple[str, int, int, np.ndarray]] = []  # (pdf_rel, page_idx, len_pts, fp)

    for pdf_path in pdf_files:
        rel = str(pdf_path.relative_to(pdf_dir))
        curves, _, _, has_fitz = _extract_pdf_vectors(pdf_path)
        if not has_fitz:
            return [
                Finding(
                    category="environment",
                    severity=Severity.HIGH,
                    title="缺少 PyMuPDF (fitz) 依赖，无法执行跨论文曲线扫描",
                    location=str(pdf_dir),
                    evidence="import fitz 失败。",
                    suggestion="请先执行 `pip install pymupdf`。",
                )
            ]
        for c in curves:
            fp = _curve_detrended_fingerprint(c.ys)
            if fp is not None:
                entries.append((rel, c.page_idx, len(c.ys), fp))

    if len(entries) < 2:
        return []

    mat = np.vstack([e[3] for e in entries])  # (M, 64)
    sim = np.abs(mat @ mat.T)
    findings: list[Finding] = []
    # 按论文对聚合命中次数
    pair_hits: dict[tuple[str, str], list[tuple[int, int, float]]] = {}

    m_cnt = len(entries)
    for i in range(m_cnt):
        rel_a, p_a, _, _ = entries[i]
        # 向量化找大于阈值的 j > i
        js = np.flatnonzero(sim[i, i + 1 :] >= threshold) + (i + 1)
        for j in js:
            rel_b, p_b, _, _ = entries[int(j)]
            if rel_a == rel_b:
                continue
            key = (min(rel_a, rel_b), max(rel_a, rel_b))
            pair_hits.setdefault(key, []).append((p_a, p_b, float(sim[i, int(j)])))

    for (pdf_a, pdf_b), hits in sorted(pair_hits.items(), key=lambda kv: -len(kv[1])):
        best_r = max(h[2] for h in hits)
        kind = "疑似重复/兄弟投稿（共享多条实验曲线）" if len(hits) >= 3 else "疑似跨论文曲线复刻/线性缩放抄袭"
        sample_pages = ", ".join(f"p.{h[0]}<->p.{h[1]}(r={h[2]:.4f})" for h in hits[:4])
        findings.append(
            Finding(
                category="corpus_copied_curve",
                severity=Severity.HIGH,
                title=f"{kind}: {pdf_a} <-> {pdf_b}",
                location=f"{pdf_a} <-> {pdf_b}",
                evidence=f"共命中 {len(hits)} 对跨论文矢量曲线（最高去趋势相关 r={best_r:.5f}），示例: {sample_pages}",
                suggestion="人工比对两篇论文对应页码图表，核实是否为未经引用的复制缩放（如乘常数系数）或双投。",
            )
        )

    # 跨论文位图比对（补纯位图论文之间的复制，矢量指纹覆盖不到）
    try:
        from .pdf_bitmap_forensics import analyze_corpus_bitmaps

        findings.extend(analyze_corpus_bitmaps(pdf_dir, cfg=cfg))
    except Exception:
        pass

    return findings
