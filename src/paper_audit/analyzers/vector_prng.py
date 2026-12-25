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


# ── 带缺口等间距曲线的 seed 断层检测（ETH Random Numbers 核心信号）─────────────
#
# 背景（2026-12-25 ETH benchmark 重测沉淀）：很多「随机数合成曲线」在 PDF 里是
# 等间距折线，但 matplotlib 的 path.simplify 会把 clip 平台段（相邻点 y 相同的
# 直线）合并掉，导致提取出的点序列在 x 上有「缺口」（索引不连续）。直接用
# `match_prng_curve` 匹配会因为索引错位而失败。
#
# 本组函数做三件事，翻正 ETH 实锤的 Random Numbers 类造假：
#   1. `_rebuild_curve_index`：由 x 间距众数重建完整等间距索引，识别缺口；
#   2. `_robust_detrend_variants`：中位数滤波去趋势（对窄 Gaussian 尖峰鲁棒），
#      并产出「一阶差分 / AR(1) 白化」变体以还原 AR(1)/cumsum 型噪声；
#   3. `detect_curve_seed_gap`：对每条曲线扫描全部 seed，检测「正确 seed 相关系数
#      显著领先次优 seed」的断层（gap），这是 ETH 反复强调的「wrong seed 差几个
#      数量级」的数学体现。

_AR1_PHI_CANDIDATES = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)
_DETREND_WINDOWS = (5, 7, 9, 11, 15, 21)

# 双阈值分层（对齐 ETH「宽进严出」）：
#   - confirmed（实锤层）：4σ 阈值，几乎零误报，可直接当铁证；
#   - candidate（候选层）：3σ 阈值，高召回（宽进），标注「疑似，需人工核查」。
# 相关系数的噪声水平 ~1/√n；真实曲线对任意 seed 都在噪声水平，只有合成曲线才会
# 出现「正确 seed 显著领先次优 seed」的断层，故分层阈值按 σ 倍数与最小阈值取大。
_CONFIRMED_SIGMA = 4.0
_CANDIDATE_SIGMA = 3.0
_CANDIDATE_CORR_FACTOR = 0.6
_CANDIDATE_GAP_FACTOR = 0.6

# ── 位图 seed 断层专属阈值（多重比较校正后，独立于上面的 σ 体系）─────────────
# 位图检测器要对「每个 seed × 每种流」扫 offset（默认 400）取 max，再在多个顶点数
# 候选 × 多个去趋势变体上取全局最优，多重比较极重：零假设（纯白噪声）下，次优 seed
# 的偶然相关被抬高到 ~0.6（r1 max≈0.71、gap max≈0.15），故「4σ × noise」的 gap 阈值
# 是给单次比较设计的，会膨胀到 ~0.58 而误杀真实 gap≈0.28 的 GGRP。
# 蒙特卡洛（65 seeds × 4 streams × 400 offset，m=50）实测：
#   零假设  gap p99.9≈0.15（max≈0.153）；备择假设（seed0 rand@382 + 重建噪声≤0.2）
#   gap 均值 0.28~0.44，r1 0.85~1.0。故用固定断层阈值：gap 才是多重比较下的稳健信号。
_BITMAP_CONFIRMED_GAP = 0.20
_BITMAP_CONFIRMED_CORR = 0.65
_BITMAP_CANDIDATE_GAP = 0.15
_BITMAP_CANDIDATE_CORR = 0.55


def _rebuild_curve_index(xs: np.ndarray) -> tuple[np.ndarray, float]:
    """由 x 间距众数重建完整等间距索引，返回 (idx, step)。

    idx[i] 表示第 i 个点对应完整等间距序列的第几个索引。若曲线被 simplify 合并
    了 clip 平台段，idx 会出现缺口（非连续），据此可还原「噪声序列被抽走」的位置。
    """
    dx = np.diff(np.sort(xs))
    if dx.size == 0:
        return np.zeros(len(xs), dtype=int), 1.0
    # 众数（用中位数更稳）：等间距序列的 dx 集中在 step 及其整数倍
    step = float(np.median(dx))
    if step <= 1e-9:
        step = 1.0
    idx = np.round((xs - float(xs[0])) / step).astype(int)
    idx = idx - int(idx.min())
    return idx, step


def _robust_detrend_variants(y: np.ndarray) -> list[tuple[str, np.ndarray, int]]:
    """对序列做鲁棒去趋势 + 白化，返回 (标签, 序列, 索引偏移) 变体供 seed 扫描。

    白化变体（覆盖 ETH 常见噪声结构）：
      - medfilt-k：中位数滤波去趋势（保留白噪声，去掉平滑趋势/窄尖峰主体）
      - medfilt-k/diff1：再去一阶差分（还原 cumsum 型噪声）
      - medfilt-k/ar1-phi：AR(1) 白化（还原 AR(1) 有色噪声，phi 扫描）

    索引偏移：diff1/ar1 白化后 sig[i] = f(res[i+1], res[i])，对应完整序列的
    第 i+1 个点，故 offset=1（即 sig 应对齐 idx[1:]）。这对「带 simplify 缺口」
    的序列至关重要——直接用 idx[:m] 会因缺口造成系统性错位。
    """
    from scipy.signal import medfilt

    n = len(y)
    variants: list[tuple[str, np.ndarray, int]] = []
    if n < 15:
        return variants
    for k in _DETREND_WINDOWS:
        if k >= n // 2:
            continue
        w = k if k % 2 == 1 else k + 1
        trend = medfilt(y, w)
        res = y - trend
        variants.append((f"medfilt-{w}", res, 0))
        if n - 1 >= 15:
            d1 = np.diff(res)
            variants.append((f"medfilt-{w}/diff1", d1, 1))
            for phi in _AR1_PHI_CANDIDATES:
                if phi == 0.0:
                    continue
                ar = res[1:] - phi * res[:-1]
                variants.append((f"medfilt-{w}/ar1-{phi}", ar, 1))
    return variants


def _corr_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def detect_curve_seed_gap(
    xs: np.ndarray,
    ys: np.ndarray,
    min_gap: float = 0.15,
    min_corr: float = 0.35,
    seed_pool: list[int] | None = None,
) -> dict | None:
    """对一条等间距矢量曲线做「seed 断层」检测。

    流程：重建索引 → 鲁棒去趋势/白化 → 全 seed 扫描 → 取相关系数断层最大的
    (seed, 白化变体)。返回命中字典，否则 None。

    判据（保守，需视觉复核）：
      - 最佳 seed 相关系数 >= min_corr；
      - 最佳 seed 与次优 seed 的相关系数差 >= min_gap（断层）；
    真实实验曲线的噪声对任意 seed 都是白噪声水平（r≈0），不会出现断层，故
    只有「噪声 = 某 seed 的伪随机流」的合成曲线才会触发。
    """
    if xs.size < 15:
        return None
    idx, _step = _rebuild_curve_index(xs)
    if int(idx.max()) + 1 < xs.size:
        return None  # 索引异常（非等间距序列），诚实跳过
    n_full = int(idx.max()) + 1
    if n_full > 5000:
        return None

    # y 归一化到 [0,1]（消量纲，但不改变噪声的相对形状）
    y_span = float(np.ptp(ys))
    if y_span < 1e-9:
        return None
    y_n = (ys - float(np.min(ys))) / y_span

    seeds = seed_pool if seed_pool is not None else TOP_SEEDS + EXTRA_SEEDS
    variants = _robust_detrend_variants(y_n)

    best_confirmed: dict | None = None
    best_candidate: dict | None = None
    for tag, sig, offset in variants:
        m = len(sig)
        if m < 15:
            continue
        sub_idx = idx[offset : offset + m]
        if int(sub_idx.max()) >= n_full:
            continue
        # 自适应显著性阈值：小样本相关系数波动大（噪声水平 ~1/√n），
        # 须要求「相关系数与断层都显著高于噪声水平」，否则短曲线易假阳性。
        # 分两档：confirmed（实锤，4σ）与 candidate（候选，3σ，宽进高召回）。
        noise = 1.0 / float(np.sqrt(max(m - 2, 1)))
        thr_conf_corr = max(min_corr, _CONFIRMED_SIGMA * noise)
        thr_conf_gap = max(min_gap, _CONFIRMED_SIGMA * noise)
        thr_cand_corr = max(min_corr * _CANDIDATE_CORR_FACTOR, _CANDIDATE_SIGMA * noise)
        thr_cand_gap = max(min_gap * _CANDIDATE_GAP_FACTOR, _CANDIDATE_SIGMA * noise)
        # 对每个 seed 生成 randn 流（RandomState 与 default_rng 双轨），取对应索引
        corrs: list[tuple[str, float]] = []
        for s in seeds:
            try:
                rs = np.random.RandomState(s)
                r_rs = rs.randn(n_full)[sub_idx]
                corrs.append((f"RandomState({s}):randn", _corr_pearson(sig, r_rs)))
                rng = np.random.default_rng(s)
                r_rng = rng.standard_normal(n_full)[sub_idx]
                corrs.append((f"default_rng({s}):normal", _corr_pearson(sig, r_rng)))
            except Exception:
                continue
        corrs.sort(key=lambda x: -x[1])
        if len(corrs) < 2:
            continue
        r1 = corrs[0][1]
        r2 = corrs[1][1]
        gap = r1 - r2
        hit = {
            "stream": corrs[0][0],
            "corr": round(r1, 4),
            "gap": round(gap, 4),
            "second_corr": round(r2, 4),
            "variant": tag,
            "n_points": m,
            "n_full": n_full,
        }
        if r1 >= thr_conf_corr and gap >= thr_conf_gap:
            if best_confirmed is None or r1 > best_confirmed["corr"]:
                best_confirmed = {**hit, "level": "confirmed"}
        elif r1 >= thr_cand_corr and gap >= thr_cand_gap:
            if best_candidate is None or r1 > best_candidate["corr"]:
                best_candidate = {**hit, "level": "candidate"}
    return best_confirmed if best_confirmed is not None else best_candidate


def detect_scatter_seed_gap(
    coord: np.ndarray,
    min_gap: float = 0.30,
    min_corr: float = 0.90,
    max_offset: int = 200,
    seed_pool: list[int] | None = None,
) -> dict | None:
    """对散点图的某坐标序列做「seed 断层」检测（覆盖 PACT / 大散点模式）。

    散点坐标通常是 `a + b*rng.random(N)` 或 `a + b*randn(N)` 的直接线性映射，
    无趋势、无索引缺口，故只需去均值归一化后扫描各 seed 的 random / rand / randn
    流，检测「正确 seed 相关系数显著领先次优 seed」的断层。

    关键：造假散点常由多个 seed 流段拼接（如 PACT 前 400 点是 random(400)，后段
    是 normal draws），故同时对「前缀长度」做检测——某个前缀可能完美命中某 seed。
    返回命中字典，否则 None。
    """
    n = len(coord)
    if n < 30:
        return None
    c = coord - coord.mean()
    std = float(np.std(c))
    if std < 1e-9:
        return None
    c = c / std

    seeds = seed_pool if seed_pool is not None else TOP_SEEDS + EXTRA_SEEDS

    # 预生成各 seed 的流（random / normal / rand / randn），避免重复生成
    streams: list[tuple[str, np.ndarray]] = []
    for s in seeds:
        rng = np.random.default_rng(s)
        streams.append((f"default_rng({s}):random", rng.random(5000)))
        rng = np.random.default_rng(s)
        streams.append((f"default_rng({s}):normal", rng.standard_normal(5000)))
        rs = np.random.RandomState(s)
        streams.append((f"RandomState({s}):rand", rs.rand(5000)))
        rs = np.random.RandomState(s)
        streams.append((f"RandomState({s}):randn", rs.randn(5000)))

    # 候选检测长度：前缀 + 完整序列
    lengths = sorted({min(n, 200), min(n, 300), min(n, 400), min(n, 500), n})

    best: dict | None = None
    for L in lengths:
        cc = c[:L]
        # 前缀用 offset=0（流开头，PACT 模式），完整序列扫 offset
        offsets = range(0, min(max_offset, 5000 - L), 1) if L == n else (0,)
        corrs: list[tuple[str, float]] = []
        for stream_name, stream in streams:
            best_r = 0.0
            for off in offsets:
                r = _corr_pearson(cc, stream[off : off + L])
                if r > best_r:
                    best_r = r
            corrs.append((stream_name, best_r))
        corrs.sort(key=lambda x: -x[1])
        if len(corrs) < 2:
            continue
        r1, r2 = corrs[0][1], corrs[1][1]
        gap = r1 - r2
        # 自适应显著性阈值，分两档：confirmed（实锤，4σ）与 candidate（候选，3σ）。
        noise = 1.0 / float(np.sqrt(max(L - 2, 1)))
        thr_conf_corr = max(min_corr, _CONFIRMED_SIGMA * noise)
        thr_conf_gap = max(min_gap, _CONFIRMED_SIGMA * noise)
        thr_cand_corr = max(min_corr * _CANDIDATE_CORR_FACTOR, _CANDIDATE_SIGMA * noise)
        thr_cand_gap = max(min_gap * _CANDIDATE_GAP_FACTOR, _CANDIDATE_SIGMA * noise)
        hit = {
            "stream": corrs[0][0],
            "corr": round(r1, 4),
            "gap": round(gap, 4),
            "second_corr": round(r2, 4),
            "n_points": L,
            "prefix_only": L < n,
        }
        if r1 >= thr_conf_corr and gap >= thr_conf_gap:
            if best is None or r1 > best["corr"]:
                best = {**hit, "level": "confirmed"}
        elif r1 >= thr_cand_corr and gap >= thr_cand_gap:
            if best is None or r1 > best["corr"]:
                best = {**hit, "level": "candidate"}
    return best


def detect_bitmap_curve_seed_gap(
    xs: np.ndarray,
    ys: np.ndarray,
    min_gap: float = 0.15,
    min_corr: float = 0.35,
    max_offset: int = 400,
    seed_pool: list[int] | None = None,
) -> dict | None:
    """对位图亚像素重建出的折线点序列做「seed 断层」检测（覆盖 GGRP 纯位图折线模式）。

    位图折线的噪声是 raw rand / randn（白噪声），叠加在平滑趋势（exp+sin 等）上。
    与矢量版的三处关键差异：
      1. y 是像素坐标（含亚像素重建误差），趋势是任意平滑曲线 → 用多项式 deg 5-8
         去趋势（比矢量版的 medfilt 更适合位图平滑趋势）；
      2. 噪声可能是 uniform `rand` 而非 normal `randn` → 双轨扫描；
      3. 噪声在全局流中的 draw offset 未知（前面可能有其它曲线消耗了 draw）→
         需对每个 seed 做 offset 扫描（GGRP 的 offset 高达 382）。
    返回命中字典（含 level: confirmed/candidate），否则 None。

    阈值：位图场景用固定断层阈值 `_BITMAP_CONFIRMED_*` / `_BITMAP_CANDIDATE_*`
    （多重比较校正后），不用「4σ × noise」——offset 扫描的多重比较已把次优 seed
    的偶然相关抬到 ~0.6，单次比较的噪声水平估计不再适用。`min_gap`/`min_corr`
    参数已弃用（保留仅向后兼容），不再参与判定。
    """
    n = int(xs.size)
    if n < 20:
        return None
    order = np.argsort(xs)
    x = xs[order].astype(float)
    y = ys[order].astype(float)
    # 位图 y 是图像坐标（行号向下递增），数据值是「向上」的，故翻转使噪声与 rand/randn
    # 流同号（否则相关系数为负，max 启发式失效）。
    y = -y

    seeds = seed_pool if seed_pool is not None else TOP_SEEDS + EXTRA_SEEDS

    # 顶点数候选：位图折线的噪声落在「顶点」上（顶点间是线性插值），逐列 trace 点是
    # 顶点的超采样，须先重采样回顶点数再做 seed 匹配（GGRP=50 顶点）。顶点数未知，
    # 故对一组候选值分别重采样，取断层最优者。
    candidates = [N for N in (30, 40, 50, 60, 80, 100, 150, 200) if N <= n]
    if not candidates:
        candidates = [min(n, 50)]

    max_cand = max(candidates)
    stream_len = max_offset + max_cand + 1

    # 预生成各 seed 的双轨流（rand / randn × RandomState / default_rng）
    streams: list[tuple[str, np.ndarray]] = []
    for s in seeds:
        for kind in ("rand", "randn"):
            try:
                rs = np.random.RandomState(s)
                streams.append((f"RandomState({s}):{kind}", rs.rand(stream_len) if kind == "rand" else rs.randn(stream_len)))
                rng = np.random.default_rng(s)
                streams.append((f"default_rng({s}):{'random' if kind == 'rand' else 'normal'}", rng.random(stream_len) if kind == "rand" else rng.standard_normal(stream_len)))
            except Exception:
                continue

    def _best_offset(sig: np.ndarray, stream: np.ndarray) -> float:
        """向量化 offset 扫描：signal 与 stream 各窗口的相关系数最大值。"""
        from numpy.lib.stride_tricks import sliding_window_view

        m = int(sig.size)
        win = sliding_window_view(stream[: max_offset + m - 1], m)
        sig_c = sig - sig.mean()
        win_c = win - win.mean(axis=1, keepdims=True)
        num = win_c @ sig_c
        den = np.sqrt((win_c ** 2).sum(axis=1) * float((sig_c ** 2).sum()))
        den[den < 1e-12] = 1e-12
        corr = num / den
        return float(corr.max())

    best_confirmed: dict | None = None
    best_candidate: dict | None = None
    for N in candidates:
        xv = np.linspace(float(x.min()), float(x.max()), N)
        yv = np.interp(xv, x, y)
        y_span = float(np.ptp(yv))
        if y_span < 1e-9:
            continue
        y_n = (yv - float(np.min(yv))) / y_span
        # 去趋势变体：多项式 deg 5-8（位图平滑趋势）+ medfilt（鲁棒）
        variants: list[tuple[str, np.ndarray]] = []
        xx = np.linspace(-1.0, 1.0, N)
        for deg in (5, 6, 7, 8):
            if N <= deg + 1:
                continue
            q, _ = np.linalg.qr(np.vander(xx, N=deg + 1))
            variants.append((f"poly{deg}", y_n - q @ (q.T @ y_n)))
        try:
            from scipy.signal import medfilt
            for k in (5, 7, 9):
                if k < N // 2:
                    variants.append((f"medfilt-{k}", y_n - medfilt(y_n, k)))
        except Exception:
            pass

        for tag, sig in variants:
            m = int(sig.size)
            # 位图用固定断层阈值（多重比较校正后），见 _BITMAP_* 常量说明。
            # 不用「4σ × noise」：offset 扫描的多重比较已把次优 seed 偶然相关抬到 ~0.6，
            # 单次比较的噪声水平估计（1/√(m-2)）不再适用。
            thr_conf_corr = _BITMAP_CONFIRMED_CORR
            thr_conf_gap = _BITMAP_CONFIRMED_GAP
            thr_cand_corr = _BITMAP_CANDIDATE_CORR
            thr_cand_gap = _BITMAP_CANDIDATE_GAP

            corrs: list[tuple[str, float]] = []
            for stream_name, stream in streams:
                corrs.append((stream_name, _best_offset(sig, stream)))
            corrs.sort(key=lambda x: -x[1])
            if len(corrs) < 2:
                continue
            r1, r2 = corrs[0][1], corrs[1][1]
            gap = r1 - r2
            hit = {
                "stream": corrs[0][0],
                "corr": round(r1, 4),
                "gap": round(gap, 4),
                "second_corr": round(r2, 4),
                "variant": tag,
                "n_points": m,
                "n_vertices": N,
            }
            if r1 >= thr_conf_corr and gap >= thr_conf_gap:
                if best_confirmed is None or r1 > best_confirmed["corr"]:
                    best_confirmed = {**hit, "level": "confirmed"}
            elif r1 >= thr_cand_corr and gap >= thr_cand_gap:
                if best_candidate is None or r1 > best_candidate["corr"]:
                    best_candidate = {**hit, "level": "candidate"}
    return best_confirmed if best_confirmed is not None else best_candidate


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
            if flagged_prng:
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

            # 2d. 散点坐标 seed 断层检测（覆盖 PACT 大散点模式：坐标 = a + b*rng.random）
            # 不受 flagged_prng 去重约束（不同散点可能对应不同 seed / 坐标维度）。
            for s in grp:
                for dim, coord in (("X", s.xs), ("Y", s.ys)):
                    hit = detect_scatter_seed_gap(coord)
                    if hit:
                        level = hit.get("level", "confirmed")
                        sev = Severity.HIGH if level == "confirmed" else Severity.MEDIUM
                        title = (
                            f"散点图 {dim} 坐标命中唯一伪随机 seed（seed 断层铁证：合成散点）"
                            if level == "confirmed"
                            else f"散点图 {dim} 坐标疑似命中伪随机 seed（候选：需人工核查）"
                        )
                        findings.append(
                            Finding(
                                category="scatter_forensics",
                                severity=sev,
                                title=title,
                                location=f"{pdf_name} (第 {page_idx} 页, RGB={s.color})",
                                evidence=(
                                    f"{hit['n_points']} 个散点的 {dim} 坐标对 `{hit['stream']}` "
                                    f"相关系数 r={hit['corr']}，显著领先次优 seed（r={hit['second_corr']}，"
                                    f"断层 gap={hit['gap']}）。真实散点坐标对任意 seed 均在白噪声水平。"
                                ),
                                suggestion="向作者索要原始数据与绘图脚本；此散点坐标由伪随机数流生成的证据极强。",
                                extra={"scatter_seed_gap": hit, "dim": dim},
                            )
                        )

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

            # 5c. seed 断层检测（带 simplify 缺口索引重建，翻正 ETH Random Numbers 类）
            # 核心信号：正确 seed 的残差相关系数显著领先次优 seed（wrong seed 差几个数量级）。
            gap_hit = detect_curve_seed_gap(c.xs, c.ys)
            if gap_hit:
                level = gap_hit.get("level", "confirmed")
                sev = Severity.HIGH if level == "confirmed" else Severity.MEDIUM
                title = (
                    "矢量曲线残差命中唯一伪随机 seed（seed 断层铁证：合成随机曲线）"
                    if level == "confirmed"
                    else "矢量曲线残差疑似命中伪随机 seed（候选：需人工核查）"
                )
                findings.append(
                    Finding(
                        category="vector_prng",
                        severity=sev,
                        title=title,
                        location=f"{rel} (第 {c.page_idx} 页)",
                        evidence=(
                            f"曲线 {len(c.ys)} 点，经鲁棒去趋势 + {gap_hit['variant']} 白化后，"
                            f"残差对 `{gap_hit['stream']}` 的相关系数 r={gap_hit['corr']}，"
                            f"显著领先次优 seed（r={gap_hit['second_corr']}，断层 gap={gap_hit['gap']}）。"
                            f"真实实验曲线对任意 seed 均在白噪声水平，此断层表明该曲线噪声"
                            f"由该 seed 的伪随机数流生成。"
                        ),
                        suggestion="向作者索要原始实验数据与绘图脚本；此图为脚本合成曲线的证据极强，请视觉复核后撤换。",
                        extra={"seed_gap": gap_hit},
                    )
                )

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


def analyze_corpus_pdfs(pdf_dir: Path, threshold: float = 0.97, cfg=None, llm_caller=None) -> list[Finding]:
    """
    跨论文 PDF 语料库扫描（覆盖 ETH 的 Copied Curves 与 Duplicated / Sibling Submissions）：
    为目录内所有 PDF 的矢量曲线计算线性缩放不变指纹，批量检出跨论文曲线抄袭或共享实验图；
    并叠加「洗稿检测」（结果表雷同 + 正文逐字雷同 + 数值复用），``llm_caller`` 仅用于后者
    无法靠 verbatim 硬证据定性的候选，不影响确定性铁证级输出。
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

    # 跨论文洗稿检测（补「结果表雷同 + 正文文本雷同 + 数值复用」，矢量曲线/位图指纹都覆盖不到）
    try:
        from .corpus_plagiarism import analyze_corpus_plagiarism

        findings.extend(analyze_corpus_plagiarism(pdf_dir, cfg=cfg, llm_caller=llm_caller))
    except Exception:
        pass

    return findings
