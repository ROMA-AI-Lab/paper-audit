"""统计显著性检验（statistical_forensics）的单元测试。"""

from __future__ import annotations

from paper_audit.analyzers.statistical_forensics import (
    _benford_chi2,
    _leading_digits,
    detect_benford,
    detect_last_digit,
)


def test_leading_digits():
    digits = _leading_digits([0.0, 123.0, 45.6, 0.789, -7.0, 9999.0])
    # 123->1, 45.6->4, 0.789->7, -7->7, 9999->9
    assert digits == [1, 4, 7, 7, 9]


def test_benford_chi2_matches_natural_data():
    # 符合 Benford 分布的自然数据（首位 1 多、9 少）卡方应较小
    import numpy as np

    rng = np.random.default_rng(0)
    # 构造首位服从 Benford 的数据：首位 d 的概率 ~ log10(1+1/d)
    import math

    digits = []
    for d in range(1, 10):
        cnt = int(_benford_prob(d) * 300)
        digits.extend([d] * cnt)
    chi2 = _benford_chi2(digits)
    assert chi2 is not None and chi2 < 20  # 接近 Benford → 卡方小


def _benford_prob(d: int) -> float:
    import math

    return math.log10(1 + 1.0 / d)


def test_benford_chi2_rejects_uniform():
    # 首位均匀分布（1-9 各占 1/9）显著偏离 Benford → 卡方大
    digits = [d for d in range(1, 10) for _ in range(50)]
    chi2 = _benford_chi2(digits)
    assert chi2 is not None and chi2 > 20


def test_detect_benford_flags_uniform():
    # 构造首位均匀分布的表格，应触发 Benford 告警
    class _Cell:
        def __init__(self, v):
            self.value = v

    class _Table:
        def __init__(self):
            self.rows = []

    tb = _Table()
    # 首位 1-9 均匀分布的大量数值
    nums = []
    for d in range(1, 10):
        nums.extend([d * 10.0, d * 100.0, d * 1000.0] * 5)
    tb.rows = [[_Cell(v) for v in nums]]
    findings = detect_benford([tb], min_samples=30)
    assert len(findings) >= 1
    assert findings[0].category == "statistical_forensics"


def test_detect_last_digit_flags_bias():
    class _Cell:
        def __init__(self, v):
            self.value = v

    class _Table:
        def __init__(self):
            self.rows = []

    # 末位数字大量是 0（凑整）
    tb = _Table()
    nums = [x * 10.0 for x in range(1, 60)]  # 末位全是 0
    tb.rows = [[_Cell(v) for v in nums]]
    findings = detect_last_digit([tb], min_samples=30)
    assert len(findings) >= 1
    assert findings[0].category == "statistical_forensics"
