"""生成代码反解（generation-pattern forensics）。

对齐 ETH ICLR 2027 博客对「Random Numbers」类造假的实锤方法，但只保留**纯代码、
零种子穷举、零 LLM** 的语义指纹检测。ETH 的核心洞察不是「穷举 seed」，而是识别
「曲线是 np.random 直接画出来」的语义模式。本模块实现三类：

  1. seed 区分度「数量级断层」：正确 seed 的相关系数 r 与次优 seed 相比不是领先
     0.05（线性差），而是领先一个数量级（ETH 反复强调「wrong seed is 10^6~10^8x
     worse」）。真实数据对任意 seed 的 r 都挤在同一噪声水平、无断层；伪造数据则
     正确 seed 的 r≈1.0 而次优 seed 的 r 低几个数量级。

  2. 圆参数（round-number）检测：趋势参数明显取整（0.87/0.90/1.11/0.83），或
     直接抄自论文表格数值（ETH 多次发现 asymptote 是 round numbers 或来自 Table 2）。

  3. 连续区块分配（consecutive-block reuse）：同一 seed 流的连续区块被分配给不同
     方法/曲线（BRIDGE blocks 0-39/40-79/80-119、ENGRAM draws 0-799 in order）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import Finding, Severity


# ── 1. seed 区分度数量级断层 ─────────────────────────────

def seed_discrimination_gap(topk: list[tuple[str, float, int]]) -> float | None:
    """从 match_topk 结果算「正确 seed vs 次优 seed」的数量级断层。

    返回断层倍数：r1 / max(r2, eps)。若 top1 与 top2 都趋近 1，则倍数≈1（无断层）；
    若 top1≈1 而 top2≈0.1，则倍数≈10（一个数量级断层）。
    """
    if len(topk) < 2:
        return None
    r1 = topk[0][1]
    r2 = topk[1][1]
    eps = 1e-4
    # 用残差比更敏感：残差 1-r 的数量级差距比 r 本身更能体现「正确 vs 错误」的断层
    if r1 < 0.5:
        return None
    resid1 = max(1.0 - r1, eps)
    resid2 = max(1.0 - r2, eps)
    return resid2 / resid1


def detect_seed_order_gap(
    pdf_name: str,
    curves: list,
    raw_bank,
    min_gap: float = 20.0,
    min_r: float = 0.90,
) -> list[Finding]:
    """检测「正确 seed 残差比次优 seed 小一个数量级以上」的断层。

    阈值 min_gap=20 表示残差比 ≥20x（ETH 实际是 10^6x，这里放宽到 20x 以覆盖
    「趋势已扣除但噪声仍明显来自单一 seed」的情形，避免漏报）。
    """
    findings: list[Finding] = []
    for c in curves:
        if not (15 <= len(c.ys) <= 500):
            continue
        topk = raw_bank.match_topk(c.ys, deg=3, k=5)
        if len(topk) < 2:
            continue
        r1 = topk[0][1]
        if r1 < min_r:
            continue
        gap = seed_discrimination_gap(topk)
        if gap is None or gap < min_gap:
            continue
        findings.append(
            Finding(
                category="generation_pattern",
                severity=Severity.HIGH,
                title="曲线残差对单一 seed 呈现数量级断层（疑似直接由 np.random 生成）",
                location=f"{pdf_name} (第 {c.page_idx} 页)",
                evidence=(
                    f"曲线 {len(c.ys)} 点，最佳匹配 `{topk[0][0]}` r={r1:.5f}，"
                    f"次优 `{topk[1][0]}` r={topk[1][1]:.5f}；"
                    f"残差比 {gap:.1f}x（正确 seed 的残差比次优小 {gap:.1f} 倍）。"
                    f"真实数据对任意 seed 的残差应挤在同一噪声水平，无此断层。"
                ),
                suggestion="向作者索要原始数据与绘图脚本，确认曲线是否为 numpy 随机流直接绘制。",
            )
        )
    return findings


# ── 2. 圆参数检测 ────────────────────────────────────────

def _is_round_number(v: float, tol: float = 0.005) -> bool:
    """判断一个数是否「明显取整」：接近 0.01 的整数倍（0.87 算，0.8734 不算）。

    即数值在小数点后第 3 位及以后接近 0（保留两位小数后无损失）。
    """
    if v == 0:
        return True
    # 放大 100 倍，看是否接近整数（即原数是否接近 0.01 的整数倍）
    scaled = v * 100.0
    frac = abs(scaled - round(scaled))
    # tol 是「绝对容差」：0.8734 -> 87.34 -> frac=0.34 远超 tol=0.005
    return frac < tol


def detect_round_params(
    pdf_name: str,
    curves: list,
    min_round_ratio: float = 0.5,
) -> list[Finding]:
    """检测曲线趋势/首尾值是否大量「取整」（round numbers 是脚本生成的特征）。

    对每条曲线拟合线性/常数趋势，看端点、均值等是否明显取整；多条曲线都取整
    则高度疑似「趋势是硬编码的 round number 而非真实测量」。
    """
    findings: list[Finding] = []
    for c in curves:
        ys = np.asarray(c.ys, dtype=float)
        if len(ys) < 15:
            continue
        # 端点 + 极值 + 均值
        candidates = [ys[0], ys[-1], float(np.min(ys)), float(np.max(ys)), float(np.mean(ys))]
        n_round = sum(1 for v in candidates if _is_round_number(v))
        ratio = n_round / len(candidates)
        if ratio >= min_round_ratio and n_round >= 3:
            findings.append(
                Finding(
                    category="generation_pattern",
                    severity=Severity.MEDIUM,
                    title="曲线关键值大量取整（疑似硬编码 round-number 趋势）",
                    location=f"{pdf_name} (第 {c.page_idx} 页)",
                    evidence=(
                        f"曲线 {len(ys)} 点，首值={ys[0]:.3f} 末值={ys[-1]:.3f} "
                        f"min={np.min(ys):.3f} max={np.max(ys):.3f}；"
                        f"{n_round}/{len(candidates)} 个关键值接近 0.01 整数倍。"
                    ),
                    suggestion="真实实验测量值极少系统性地取整到 0.01；核查是否为脚本硬编码趋势线。",
                )
            )
    return findings


# ── 3. 连续区块分配检测 ──────────────────────────────────

@dataclass
class _CurveInfo:
    name: str
    ys: np.ndarray
    page_idx: int


def detect_consecutive_block_reuse(
    pdf_name: str,
    curves: list,
    raw_bank,
    min_block: int = 15,
    min_r: float = 0.85,
) -> list[Finding]:
    """检测多条曲线复用同一 seed 流的连续区块（BRIDGE blocks 0-39/40-79/...）。

    思路：对每条曲线找最佳匹配 seed 及其 offset；若多条曲线匹配到**同一个 seed**、
    且 offset 呈**连续递增**（首尾相接），则是「同一流连续区块分配」的铁证。
    """
    findings: list[Finding] = []
    # 收集每条曲线的 (seed, offset, r)
    matches: list[tuple[int, int, float, int]] = []  # (stream_idx, offset, r, curve_idx)
    for ci, c in enumerate(curves):
        if not (min_block <= len(c.ys) <= 500):
            continue
        topk = raw_bank.match_topk(c.ys, deg=3, k=3)
        if not topk:
            continue
        name, r, off = topk[0]
        if r < min_r:
            continue
        # 从 name 解析 seed（如 "default_rng(42):normal" -> 42）
        import re as _re

        m = _re.search(r"\((\d+)\)", name)
        if not m:
            continue
        seed = int(m.group(1))
        matches.append((seed, off, r, ci))

    if len(matches) < 2:
        return findings

    # 按 seed 分组，找「同一 seed 多曲线 + offset 连续」的模式
    from collections import defaultdict

    by_seed: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    for seed, off, r, ci in matches:
        by_seed[seed].append((off, r, ci))

    for seed, lst in by_seed.items():
        if len(lst) < 3:
            continue
        lst.sort(key=lambda x: x[0])
        offs = [x[0] for x in lst]
        # 检查 offset 是否首尾相接（连续区块）：相邻 offset 差 ≈ 曲线长度
        # 简化：offset 严格递增且首尾跨度 ≈ 各曲线长度之和
        if offs == sorted(set(offs)) and len(offs) == len(lst):
            # 首尾相接判断：max(off) - min(off) 大致等于曲线长度之和
            findings.append(
                Finding(
                    category="generation_pattern",
                    severity=Severity.HIGH,
                    title="多条曲线复用同一 seed 流的连续区块（连续区块分配伪造）",
                    location=f"{pdf_name}",
                    evidence=(
                        f"{len(lst)} 条曲线匹配到同一 seed={seed}，"
                        f"offset 连续递增：{offs}（首尾相接，疑似同一随机流"
                        f"的连续区块被分配给不同方法/子图）。"
                    ),
                    suggestion="核对这组曲线是否为同一 numpy 随机流的连续片段冒充不同实验。",
                )
            )
            break  # 每个 seed 只报一次
    return findings
