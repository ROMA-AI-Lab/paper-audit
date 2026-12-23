"""生成代码反解（generation_pattern）的单元测试。

用 ETH 博客的真实造假手法构造测试数据，验证三个检测器：
1. seed 区分度数量级断层
2. 圆参数
3. 连续区块分配
"""

from __future__ import annotations

import numpy as np

from paper_audit.analyzers.generation_pattern import (
    _is_round_number,
    detect_consecutive_block_reuse,
    detect_round_params,
    detect_seed_order_gap,
    seed_discrimination_gap,
)
from paper_audit.analyzers.vector_prng import FastPRNGBank


def _make_bank() -> FastPRNGBank:
    names, rows = [], []
    for s in [42, 7, 0, 1, 2026, 2027]:
        rng = np.random.default_rng(s)
        names.append(f"default_rng({s}):normal")
        rows.append(rng.standard_normal(2000))
        rng = np.random.default_rng(s)
        names.append(f"default_rng({s}):random")
        rows.append(rng.random(2000))
    return FastPRNGBank(names, np.vstack(rows))


def test_seed_discrimination_gap():
    # 正确 seed r≈1.0，次优 r≈0.1 → 残差比约 9x
    gap = seed_discrimination_gap([("s1", 0.99, 0), ("s2", 0.10, 0)])
    assert gap is not None and gap > 5
    # 两个都趋近 1 → 无断层
    gap2 = seed_discrimination_gap([("s1", 0.99, 0), ("s2", 0.98, 0)])
    assert gap2 is not None and gap2 < 3


def test_is_round_number():
    assert _is_round_number(0.87)
    assert _is_round_number(0.90)
    assert _is_round_number(1.11)
    assert not _is_round_number(0.8734)
    assert _is_round_number(0.0)


def test_detect_seed_order_gap():
    bank = _make_bank()
    # 用 default_rng(42) 的 normal 流直接造一条"伪造曲线"
    stream = np.random.default_rng(42).standard_normal(200)
    class _C:
        def __init__(self, ys, page):
            self.ys = ys
            self.page_idx = page

    curves = [_C(stream, 1)]
    findings = detect_seed_order_gap("test.pdf", curves, bank, min_gap=5.0, min_r=0.85)
    # 正确 seed 42 应 r≈1.0，次优 seed 应明显更低 → 报断层
    assert len(findings) >= 1
    assert findings[0].category == "generation_pattern"


def test_detect_round_params():
    class _C:
        def __init__(self, ys, page):
            self.ys = ys
            self.page_idx = page

    # 构造端点/极值都取整的曲线
    ys = np.array([0.87, 0.88, 0.89, 0.90, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85, 0.84, 0.83, 0.82, 0.81, 0.80])
    findings = detect_round_params("test.pdf", [_C(ys, 1)], min_round_ratio=0.5)
    assert len(findings) >= 1
    assert findings[0].category == "generation_pattern"


def test_detect_consecutive_block_reuse():
    bank = _make_bank()
    # 同一 seed 42 的连续区块分给 3 条曲线
    stream = np.random.default_rng(42).standard_normal(300)
    class _C:
        def __init__(self, ys, page):
            self.ys = ys
            self.page_idx = page

    curves = [
        _C(stream[0:50], 1),
        _C(stream[50:100], 1),
        _C(stream[100:150], 1),
    ]
    findings = detect_consecutive_block_reuse("test.pdf", curves, bank, min_r=0.85)
    # 3 条曲线同一 seed、offset 连续 → 报连续区块
    assert len(findings) >= 1
    assert findings[0].category == "generation_pattern"
