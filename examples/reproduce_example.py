#!/usr/bin/env python3
"""reproduce_example.py — paper-audit `--raw-data` 的绘图脚本示例（--dump 协议）。

这是一个「复制即用」的最小示例，演示如何让论文的绘图脚本能被 paper-audit
自动重跑并做「重跑曲线 vs 论文呈现曲线」逐点比对。

关键约定（--dump 协议）
------------------------
paper-audit 会以如下方式调用你的脚本：:

    python3 your_plot_script.py --dump /path/to/out.json

脚本必须把要画进论文图里的每条曲线，以「点序列 JSON」写到 out.json，
支持以下两种格式（任选其一）：

1. 多曲线列表（推荐）::

       [{"name": "Ours", "x": [0, 1, 2], "y": [0.1, 0.5, 0.9]}, ...]

2. 单曲线::

       {"x": [0, 1, 2], "y": [0.1, 0.5, 0.9]}

脚本本身平时仍可正常 `python3 your_plot_script.py` 画图；只有检测到 `--dump`
参数时才额外写出点序列。这样既不影响你平时用，又能被审计工具复现。

本示例脚本用法
--------------
    python3 reproduce_example.py              # 正常「画图」（无 matplotlib 时仅打印）
    python3 reproduce_example.py --dump out.json   # 写出点序列供 paper-audit 比对
"""

from __future__ import annotations

import argparse
import json
import sys


def make_curve(seed: int = 0, noise: float = 0.01) -> dict:
    """生成一条「收敛型」实验曲线（用确定性伪随机，保证可复现）。"""
    # 实际使用中，请替换成你自己的数据加载 + 计算逻辑。
    import math
    import random

    rng = random.Random(seed)
    n = 60
    x = [i for i in range(n)]
    y = [1.0 - 0.8 * math.exp(-i / 12.0) + rng.uniform(-noise, noise) for i in x]
    return {"name": f"curve_seed{seed}", "x": x, "y": y}


def main() -> int:
    parser = argparse.ArgumentParser(description="paper-audit --raw-data 绘图脚本示例")
    parser.add_argument("--dump", help="把曲线点序列写入该 JSON 文件（paper-audit 协议）")
    args = parser.parse_args()

    curves = [make_curve(seed=s) for s in (0, 1, 2)]

    if args.dump:
        # ── paper-audit 复现协议：写出点序列 ──
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump(curves, f, ensure_ascii=False)
        print(f"[dump] 已写出 {len(curves)} 条曲线到 {args.dump}", file=sys.stderr)
        return 0

    # ── 平时正常画图（无 matplotlib 时优雅降级） ──
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("未安装 matplotlib，跳过画图；点序列可用 `--dump` 导出。", file=sys.stderr)
        return 0

    for c in curves:
        plt.plot(c["x"], c["y"], label=c["name"])
    plt.xlabel("epoch")
    plt.ylabel("metric")
    plt.legend()
    plt.title("reproduce_example curves")
    plt.savefig("reproduce_example.png", dpi=150)
    print("已保存 reproduce_example.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
