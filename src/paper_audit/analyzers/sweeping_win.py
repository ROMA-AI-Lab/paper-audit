"""全面险胜检测（sweeping-marginal-win）。

针对「学生论文自己的方法每次都赢所有 baseline，而且都只赢一点点」这一高度可疑的模式。

核心思想（纯内部计算，零外部依赖）：
- 真实研究中，一个方法很少能在 *所有* 数据集/指标上 *处处* 压过所有基线；
  通常有强有弱，某些单元上会输。
- 「处处险胜」——即目标方法在每一个可比单元上都 ≥ 所有基线，但平均优势极小
  （落在某个窄区间内）且没有任何一处显著领先——是「挑好种子 / 好 epoch /
  人工微调数值」的典型指纹。

判定条件（全部满足才报警，控制误报）：
  1. 目标方法（通常是加粗行，或由配置显式指定）在 N 个可比单元（行×指标列）上
     全部不劣于所有基线（win >= 0），且 N >= min_units（默认 5）。
  2. 平均相对优势落在 [min_margin, max_margin] 窄区间内（默认 0.0005~0.01，
     即 0.05~1 个百分点），即「只赢一点点」。
  3. 没有任何一个单元的相对优势超过 lead_threshold（默认 0.02，2 个百分点），
     即「没有一处是显著领先」。

输出：
  - 满足上述条件 → HIGH 或 MEDIUM 告警（按领先度进一步区分）。
  - 若「处处不劣」但平均优势中等偏大，只出 INFO 提示（不是险胜，不必惊动）。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import ProjectConfig
from ..models import Finding, Severity

# 可配置阈值（也允许通过 .paperaudit.yml 的 sweeping_win 段覆盖，见 _merge_config）
DEFAULT_MIN_UNITS = 5          # 至少多少个可比单元才启动检测
DEFAULT_MIN_MARGIN = 0.0005    # 平均优势下限（0.05 个百分点）
DEFAULT_MAX_MARGIN = 0.01      # 平均优势上限（1 个百分点，超出即不算"险胜"）
DEFAULT_LEAD_THRESHOLD = 0.02  # 单点领先上限（2 个百分点，超过即算"显著领先"）

# 判定「目标方法」的自适应关键词（加粗行优先，其次看名字）
SELF_HINTS = (
    "ours", "our ", "proposed", "this work", "our model", "our method",
    "(ours)", "本文", "我们", "本方法", "提出", "our approach",
)


@dataclass
class _Cell:
    row: str
    col: str
    value: float
    is_bold: bool


def _is_self_row(row_name: str) -> bool:
    r = row_name.lower()
    return any(h in r for h in SELF_HINTS)


def _merge_config(cfg: ProjectConfig) -> dict:
    """从 ProjectConfig 读取 sweeping_win 覆盖（若未来扩展支持）。"""
    # ProjectConfig 目前没有 sweeping_win 字段；预留扩展点，默认用常量。
    return {
        "min_units": DEFAULT_MIN_UNITS,
        "min_margin": DEFAULT_MIN_MARGIN,
        "max_margin": DEFAULT_MAX_MARGIN,
        "lead_threshold": DEFAULT_LEAD_THRESHOLD,
    }


def detect_sweeping_win(tables, cfg: ProjectConfig | None = None) -> list[Finding]:
    """跨表格聚合，检测「目标方法处处险胜所有基线」模式。

    参数 tables 为 table_forensics.ParsedTable 列表（复用其解析结果）。
    """
    cfg = cfg or ProjectConfig()
    th = _merge_config(cfg)
    findings: list[Finding] = []

    # 1. 收集所有 (方法行, 指标列) -> 数值 的单元，并标记是否加粗、是否疑似自身方法
    cells: list[_Cell] = []
    for tb in tables:
        if len(tb.headers) < 2:
            continue
        col_headers = tb.headers[1:]
        for row_name, row_cells in tb.rows:
            for idx, c in enumerate(row_cells):
                if c is None or idx >= len(col_headers):
                    continue
                cells.append(_Cell(row=row_name, col=col_headers[idx], value=c.value, is_bold=c.is_bold))

    if not cells:
        return findings

    # 2. 识别「自身方法」行：优先加粗行，其次名字命中 SELF_HINTS
    bold_rows = {c.row for c in cells if c.is_bold}
    self_rows: set[str] = set()
    if bold_rows:
        # 加粗行就是候选自身方法（论文惯例）
        self_rows = bold_rows
    else:
        self_rows = {c.row for c in cells if _is_self_row(c.row)}
        if not self_rows:
            # 都没有显式信号 → 无法可靠判定，跳过（不瞎猜，避免误报）
            return findings

    # 3. 对每个「自身方法」，找出可比单元（同一指标列下，与基线同行可比）
    baseline_rows = {c.row for c in cells if c.row not in self_rows}

    for self_row in sorted(self_rows):
        # 自身方法在所有 (列) 上的值
        self_by_col: dict[str, float] = {
            c.col: c.value for c in cells if c.row == self_row
        }
        # 每个列上，基线的值列表
        base_by_col: dict[str, list[float]] = {}
        for c in cells:
            if c.row in baseline_rows and c.col in self_by_col:
                base_by_col.setdefault(c.col, []).append(c.value)

        # 可比单元：自身方法有值 且 该列至少有 1 个基线
        comparable_cols = [
            col for col, sv in self_by_col.items()
            if col in base_by_col and base_by_col[col]
        ]
        if len(comparable_cols) < th["min_units"]:
            continue

        # 4. 逐单元比较：自身 vs 该列最好基线
        margins: list[float] = []   # 相对优势 (self - best_base) / best_base
        wins = 0
        total = 0
        unit_detail: list[tuple[str, float, float]] = []
        for col in comparable_cols:
            sv = self_by_col[col]
            best_base = max(base_by_col[col])  # 指标默认越大越好
            total += 1
            if sv >= best_base - 1e-12:
                wins += 1
            # 相对优势，处理 best_base 为 0 的退化
            denom = max(abs(best_base), 1e-6)
            m = (sv - best_base) / denom
            margins.append(m)
            unit_detail.append((col, sv, best_base))

        # 5. 判定
        if wins < total:
            # 不是处处胜，直接排除（真实研究常有输的单元，不报）
            continue

        avg_margin = sum(margins) / len(margins)
        max_margin = max(margins)
        n_units = len(margins)

        evidence_lines = [
            f"方法 `{self_row}` 在 {n_units} 个可比单元（指标×数据集）上全部不劣于所有基线；",
            f"平均相对优势 {avg_margin*100:.2f} 个百分点，单点最大优势 {max_margin*100:.2f} 个百分点。",
        ]
        # 列出前几个单元供复核
        sample = "; ".join(
            f"{col}={sv:.4f} vs 基线最好 {bb:.4f}"
            for col, sv, bb in unit_detail[:6]
        )
        evidence_lines.append(f"示例: {sample}")

        if th["min_margin"] <= avg_margin <= th["max_margin"] and max_margin <= th["lead_threshold"]:
            # 处处险胜、且无一处显著领先 → 高度可疑
            severity = Severity.HIGH if avg_margin <= th["max_margin"] / 2 else Severity.MEDIUM
            findings.append(
                Finding(
                    category="sweeping_win",
                    severity=severity,
                    title="方法处处险胜所有基线且无一处显著领先",
                    location=f"跨 {n_units} 个可比单元（方法 `{self_row}`）",
                    evidence=" ".join(evidence_lines),
                    suggestion=(
                        "真实方法通常在某些数据集/指标上会输。若处处以极小优势取胜，"
                        "请核查是否存在挑选最优种子/epoch、或对数值做了统一微调。"
                        "建议要求作者提供多次随机种子下的均值±方差，确认优势是否稳健。"
                    ),
                    extra={
                        "method": self_row,
                        "units": n_units,
                        "wins": wins,
                        "avg_margin": round(avg_margin, 6),
                        "max_margin": round(max_margin, 6),
                    },
                )
            )
        elif max_margin > th["lead_threshold"]:
            # 处处胜，但至少有一处显著领先 → 属正常强势，不报
            pass
        else:
            # 处处胜但优势极小（低于下限，可能是四舍五入导致的平局）→ 仅 INFO 提示
            findings.append(
                Finding(
                    category="sweeping_win",
                    severity=Severity.INFO,
                    title="方法处处不劣于基线但优势极为微弱（接近平局）",
                    location=f"跨 {n_units} 个可比单元（方法 `{self_row}`）",
                    evidence=" ".join(evidence_lines),
                    suggestion="优势接近零可能只是并列/取整，通常无需处理，但可顺带核对是否漏写±std。",
                    extra={"method": self_row, "units": n_units, "avg_margin": round(avg_margin, 6)},
                )
            )

    return findings
