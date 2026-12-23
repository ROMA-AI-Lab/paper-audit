"""分数操纵检测（score manipulation）。

对标 ETH SRI Lab ICLR 2027 调查博客的 "Manipulated Scores" 类造假，
覆盖三种**纯内部算术验证**（零外部真值库依赖）的典型手法：

1. **平均值算术验证**（SAPO #34726 手法）：
   表中某行的 Avg/Mean 列与其数据格的真实算术平均不符（偏高达 +2~+3），
   而其他行的 Avg 计算正确 —— 说明该行平均值被手工改写以制造虚假排名。

2. **精确整数偏移检测**（DP-Merging #39341 手法）：
   两行 baseline 之间（或同一论文不同表格的行之间）相差精确的整数偏移
   （10/20/30），且几乎全部单元格同时满足 —— 不是独立实验的随机差异，
   而是"从已发表表格复制后整体减一个整数"。

3. **精确减 0.1 / 0.01 检测**（HiKGR #31498 手法）：
   多个单元格的数值相对某个"真值"精确地少 0.1 或 0.01（即第一位/第二位
   小数被减一），且偏差方向单一（只降不升）—— 人为压 baseline。

注意：本模块**只做内部一致性检测**，不依赖外部真值库。要复现 ETH 的
"与已发表文献逐格比对"（83/108 格吻合、13 格只降不升）需要外部基线真值库，
那是另一条工作线（见 benchmark 的 DATASET_PLAN）。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..config import ProjectConfig
from ..models import Finding, Severity

# Avg / Mean 列的识别关键词
AVG_COL_HINTS = ("avg", "average", "mean", "overall", "平均")

# 阈值
AVG_DISCREPANCY = 1.0          # 行的 Avg 与真实均值偏差超过 1.0（绝对）才可疑
AVG_OTHERS_TOL = 0.15          # 其他行的 Avg 计算误差容忍（ETH 用 ±0.15）
INT_OFFSET_MIN_UNITS = 5       # 整数偏移至少覆盖多少个单元格才算系统性
INT_OFFSET_CANDIDATES = (1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100)
DECIMAL_DROP_MIN_UNITS = 6     # 精确减 0.1 至少覆盖多少个单元格（放宽到 6，降低误报）
DECIMAL_DROP_HIT_RATIO = 0.85  # 命中率阈值：≥85% 的单元格都精确相差才判系统性（原 0.6 太松）
DECIMAL_DROPS = (0.1, 0.01)    # 精确减 0.1 或 0.01


@dataclass
class _RowData:
    row_name: str
    file_rel: str
    line_no: int
    caption: str
    values: list[float]  # 该行所有数值单元格（不含 Avg 列本身）


def _is_avg_col(col_name: str) -> bool:
    c = col_name.lower()
    return any(h in c for h in AVG_COL_HINTS)


def _split_avg_rows(tables) -> tuple[list[_RowData], list[tuple[_RowData, float, float]]]:
    """把每个表拆成「普通数据行」和「带 Avg 列的行」。

    返回 (all_data_rows, avg_rows)。avg_rows 为 (row, 表内声明Avg值, 真实均值)。
    """
    data_rows: list[_RowData] = []
    avg_rows: list[tuple[_RowData, float, float]] = []

    for tb in tables:
        if len(tb.headers) < 2:
            continue
        col_headers = tb.headers[1:]  # 去掉行名列
        for row_name, row_cells in tb.rows:
            values: list[float] = []
            avg_declared: float | None = None
            for idx, c in enumerate(row_cells):
                if c is None:
                    continue
                if idx < len(col_headers) and _is_avg_col(col_headers[idx]):
                    avg_declared = c.value
                    continue
                values.append(c.value)
            if not values:
                continue
            rd = _RowData(row_name, tb.file_rel, tb.line_no, tb.caption, values)
            data_rows.append(rd)
            if avg_declared is not None and len(values) >= 2:
                true_mean = float(np.mean(values))
                avg_rows.append((rd, avg_declared, true_mean))

    return data_rows, avg_rows


def _detect_avg_manipulation(avg_rows: list[tuple[_RowData, float, float]]) -> list[Finding]:
    """检测 Avg 列被手工改写：某行 Avg 与其真实均值偏差大，而其他行正常。"""
    findings: list[Finding] = []
    if not avg_rows:
        return findings

    # 统计所有行的 |声明Avg - 真实均值|
    errors = [abs(decl - mean) for _, decl, mean in avg_rows]
    if not errors:
        return findings

    # 其他行的正常误差水平（用中位数，抗异常值）
    median_err = float(np.median(errors))
    # 只有当整体误差很小（说明 Avg 列普遍是正确计算的），某行突然偏差大才可疑
    if median_err > AVG_OTHERS_TOL:
        return findings

    for rd, decl, mean in avg_rows:
        diff = decl - mean
        if abs(diff) >= AVG_DISCREPANCY:
            findings.append(
                Finding(
                    category="score_manipulation",
                    severity=Severity.HIGH,
                    title=f"表格「平均分」列与真实算术平均严重不符（疑似手工改写以制造虚假排名）",
                    location=f"{rd.file_rel}:{rd.line_no} (行 `{rd.row_name}`)",
                    evidence=(
                        f"该行声明 Avg={decl:.2f}，但其 {len(rd.values)} 个数据格的"
                        f"真实算术平均为 {mean:.2f}，偏差 {diff:+.2f}；"
                        f"而同表其他行的 Avg 计算误差中位数仅 {median_err:.2f}（正常）。"
                    ),
                    suggestion=(
                        "重新计算该行所有单元格的算术平均，确认 Avg 是否为手工改写。"
                        "真实论文中 Avg 应与各格均值一致（四舍五入误差通常 <0.1）。"
                    ),
                    extra={"row": rd.row_name, "declared_avg": round(decl, 4), "true_mean": round(mean, 4)},
                )
            )
    return findings


def _detect_integer_offset(data_rows: list[_RowData]) -> list[Finding]:
    """检测两行之间相差精确整数偏移（从已发表表复制后整体减 N）。"""
    findings: list[Finding] = []
    # 按 (file_rel, line_no) 分组，只比较同表内的行对（跨表行对齐难）
    by_table: dict[tuple, list[_RowData]] = defaultdict(list)
    for rd in data_rows:
        by_table[(rd.file_rel, rd.line_no, rd.caption)].append(rd)

    for (frel, lno, cap), rows in by_table.items():
        n = len(rows)
        for i in range(n):
            for j in range(i + 1, n):
                ra, rb = rows[i], rows[j]
                # 只比较长度相近（列数一致）的两行
                if abs(len(ra.values) - len(rb.values)) > 1:
                    continue
                common = min(len(ra.values), len(rb.values))
                if common < INT_OFFSET_MIN_UNITS:
                    continue
                a = np.array(ra.values[:common])
                b = np.array(rb.values[:common])
                for off in INT_OFFSET_CANDIDATES:
                    # 检查 b 是否约等于 a - off（或 a + off）——允许 ±0.05 的取整误差
                    diff_ab = a - b
                    hit_minus = np.mean(np.abs(diff_ab - off) < 0.051)
                    hit_plus = np.mean(np.abs(diff_ab + off) < 0.051)
                    if hit_minus >= 0.8 or hit_plus >= 0.8:
                        direction = "减" if hit_minus >= hit_plus else "加"
                        hit = max(hit_minus, hit_plus)
                        findings.append(
                            Finding(
                                category="score_manipulation",
                                severity=Severity.HIGH,
                                title=f"两行 baseline 数值相差精确整数偏移 {off}（疑似从已发表表复制后整体{direction}偏移）",
                                location=f"{frel}:{lno} (行 `{ra.row_name}` vs `{rb.row_name}`)",
                                evidence=(
                                    f"共 {common} 个可比单元格中，{int(hit*common)} 个满足"
                                    f" `{ra.row_name} - {rb.row_name}` ≈ {off}（±0.05），"
                                    f"命中率 {hit*100:.0f}%。独立实验产生的随机差异不可能"
                                    f"系统性对齐到精确整数。"
                                ),
                                suggestion=(
                                    "核查这两行是否来自同一份已发表表格（如复制的 baseline），"
                                    "以及其中一行是否被整体减去固定整数以制造优势。"
                                ),
                                extra={"row_a": ra.row_name, "row_b": rb.row_name, "offset": off, "hit_units": int(hit * common)},
                            )
                        )
                        break  # 一对行只报一次最强偏移
    return findings


def _detect_decimal_drop(data_rows: list[_RowData]) -> list[Finding]:
    """检测多个单元格数值精确少 0.1 / 0.01（人为压 baseline）。"""
    findings: list[Finding] = []
    by_table: dict[tuple, list[_RowData]] = defaultdict(list)
    for rd in data_rows:
        by_table[(rd.file_rel, rd.line_no, rd.caption)].append(rd)

    for (frel, lno, cap), rows in by_table.items():
        n = len(rows)
        for i in range(n):
            for j in range(i + 1, n):
                ra, rb = rows[i], rows[j]
                common = min(len(ra.values), len(rb.values))
                if common < DECIMAL_DROP_MIN_UNITS:
                    continue
                a = np.array(ra.values[:common])
                b = np.array(rb.values[:common])
                for drop in DECIMAL_DROPS:
                    diff = a - b
                    hit_down = np.mean(np.abs(diff - drop) < drop * 0.6)
                    hit_up = np.mean(np.abs(diff + drop) < drop * 0.6)
                    if hit_down >= DECIMAL_DROP_HIT_RATIO or hit_up >= DECIMAL_DROP_HIT_RATIO:
                        hit = max(hit_down, hit_up)
                        direction = "偏低" if hit_down >= hit_up else "偏高"
                        findings.append(
                            Finding(
                                category="score_manipulation",
                                severity=Severity.MEDIUM,
                                title=f"多个单元格数值精确相差 {drop}（疑似对 baseline 逐格{direction}微调）",
                                location=f"{frel}:{lno} (行 `{ra.row_name}` vs `{rb.row_name}`)",
                                evidence=(
                                    f"共 {common} 个可比单元格中，{int(hit*common)} 个相差恰好 ≈{drop}，"
                                    f"命中率 {hit*100:.0f}%。系统性同向微调多位小数是人为篡改的典型指纹。"
                                ),
                                suggestion="核对这两行数值是否源自同一份公开结果，其中一行是否被逐格下调了固定幅度。",
                                extra={"row_a": ra.row_name, "row_b": rb.row_name, "drop": drop, "hit_units": int(hit * common)},
                            )
                        )
                        break
    return findings


def detect_score_manipulation(tables, cfg: ProjectConfig | None = None) -> list[Finding]:
    """跨表格聚合，检测三类分数操纵（纯内部算术，零外部依赖）。"""
    cfg = cfg or ProjectConfig()
    data_rows, avg_rows = _split_avg_rows(tables)
    findings: list[Finding] = []
    findings.extend(_detect_avg_manipulation(avg_rows))
    findings.extend(_detect_integer_offset(data_rows))
    findings.extend(_detect_decimal_drop(data_rows))
    return findings
