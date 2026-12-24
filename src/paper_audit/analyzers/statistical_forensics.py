"""统计显著性检验（statistical forensics）。

防「险胜」的硬核版：用数字分布的统计规律识别异常数值。

  1. Benford 定律（首位数字分布）：真实测量数据（跨数量级、自然增长）的首位数字
     服从 Benford 分布（1 占 ~30%，9 占 ~4.6%）。人工捏造/篡改的数值往往偏离，
     首位数字分布异常均匀或集中于某几类。

  2. 末位数字分布：真实数据末位数字应近似均匀；人为篡改常在末位留下痕迹
     （如末位数字分布异常集中，说明是手动凑数）。

注意：Benford 定律只对「跨多个数量级」的数据有效，不适合单一量级的数据
（如百分比都集中在 60-90%）。因此这里用「宽松阈值 + 明确提示局限」，避免误报。
"""

from __future__ import annotations

import math

import numpy as np

from ..models import Finding, Severity

# Benford 理论分布（首位数字 1-9 的概率）
_BENFORD = [math.log10(1 + 1.0 / d) for d in range(1, 10)]


def _leading_digits(nums: list[float]) -> list[int]:
    """提取非零数值的首位数字（1-9），跳过 0 与负数取绝对值。"""
    digits: list[int] = []
    for n in nums:
        a = abs(n)
        if a < 1e-12:
            continue
        # 归一化到 [1, 10)
        while a >= 10.0:
            a /= 10.0
        while a < 1.0:
            a *= 10.0
        d = int(a)
        if 1 <= d <= 9:
            digits.append(d)
    return digits


def _benford_chi2(digits: list[int]) -> float | None:
    """计算首位数字分布与 Benford 分布的卡方统计量。样本过小返回 None。"""
    n = len(digits)
    if n < 30:  # Benford 检验需要足够样本
        return None
    obs = [digits.count(d) for d in range(1, 10)]
    exp = [p * n for p in _BENFORD]
    chi2 = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
    return chi2


def detect_benford(
    parsed_tables: list,
    min_samples: int = 30,
    chi2_threshold: float | None = None,  # 默认 15.5 (df=8, p<0.05)，可由 .paperaudit.yml 覆盖
) -> list[Finding]:
    """检测表格数值的首位数字分布是否偏离 Benford 定律。"""
    from ..config import ProjectConfig

    if chi2_threshold is None:
        chi2_threshold = ProjectConfig().threshold("benford_chi2")

    findings: list[Finding] = []
    all_nums: list[float] = []
    for tb in parsed_tables:
        for row in getattr(tb, "rows", []) or []:
            for cell in row or []:
                v = _cell_value(cell)
                if isinstance(v, (int, float)):
                    all_nums.append(float(v))

    digits = _leading_digits(all_nums)
    chi2 = _benford_chi2(digits)
    if chi2 is None or chi2 < chi2_threshold:
        return findings

    # 计算实际分布，供证据展示
    obs = [digits.count(d) for d in range(1, 10)]
    n = len(digits)
    obs_pct = [o / n for o in obs]
    findings.append(
        Finding(
            category="statistical_forensics",
            severity=Severity.MEDIUM,
            title="表格数值首位数字分布显著偏离 Benford 定律（疑似人工捏造/凑数）",
            location="statistical_forensics",
            evidence=(
                f"共 {n} 个非零数值，首位数字分布为 "
                + ", ".join(f"{d}→{pct:.1%}" for d, pct in zip(range(1, 10), obs_pct))
                + f"，与 Benford 分布卡方统计量 χ²={chi2:.1f}（df=8，p<0.05 阈值 {chi2_threshold:.1f}）。"
            ),
            suggestion=(
                "Benford 偏离可能是人工捏造，也可能仅是数据量级单一所致；"
                "建议人工核查数值来源，确认是否为真实测量。"
            ),
        )
    )
    return findings


def detect_last_digit(
    parsed_tables: list,
    min_samples: int = 30,
    bias_threshold: float | None = None,
) -> list[Finding]:
    """检测末位数字分布是否异常集中（人为凑数的痕迹）。"""
    from ..config import ProjectConfig

    if bias_threshold is None:
        bias_threshold = ProjectConfig().threshold("last_digit_bias")

    findings: list[Finding] = []
    all_nums: list[float] = []
    for tb in parsed_tables:
        for row in getattr(tb, "rows", []) or []:
            for cell in row or []:
                v = _cell_value(cell)
                if isinstance(v, (int, float)):
                    all_nums.append(float(v))

    # 提取末位数字（小数最后一位有效数字）
    last_digits: list[int] = []
    for n in all_nums:
        a = abs(n)
        if a < 1e-12:
            continue
        # 取最后一位小数（若有小数），否则取个位
        s = f"{a:.4f}".rstrip("0").rstrip(".")
        if "." in s:
            last = s[-1]
        else:
            last = s[-1]
        if last.isdigit():
            last_digits.append(int(last))

    if len(last_digits) < min_samples:
        return findings

    counts = [last_digits.count(d) for d in range(10)]
    n = len(last_digits)
    max_ratio = max(counts) / n
    if max_ratio < bias_threshold:
        return findings

    max_digit = counts.index(max(counts))
    findings.append(
        Finding(
            category="statistical_forensics",
            severity=Severity.MEDIUM,
            title="表格数值末位数字分布异常集中（疑似手动凑数/系统舍入）",
            location="statistical_forensics",
            evidence=(
                f"共 {n} 个数值，末位数字 {max_digit} 出现 {counts[max_digit]} 次"
                f"（占 {max_ratio:.1%}），显著高于均匀分布的 10%。"
            ),
            suggestion="核查这些数值是否为手动填写/凑数，而非真实测量结果的如实记录。",
        )
    )
    return findings


def _cell_value(cell) -> float | int | None:
    """兼容 CellNum（有 .value）与原始字符串两种单元格形态。"""
    if hasattr(cell, "value"):
        return cell.value
    if isinstance(cell, (int, float)):
        return cell
    if isinstance(cell, str):
        import re

        m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)", cell)
        if m:
            return float(m.group(1))
    return None
