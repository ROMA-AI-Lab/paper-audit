from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

from ..config import ProjectConfig
from ..models import Finding, Severity

DISCRETE_HINTS = (
    "acc", "accuracy", "hit@", "hits@", "recall", "precision", "f1",
    "ndcg", "mrr", "map", "auc", "roc", "ap", "success", "pass@", "em", "%"
)
CONTINUOUS_HINTS = (
    "loss", "rmse", "mae", "mse", "ppl", "perplexity", "time",
    "latency", "ms", "sec", "memory", "mb", "gb", "flops", "speedup"
)
SUSPICIOUS_COMMENT_RE = re.compile(
    r"(placeholder|fake|synthetic|dummy|fabricat|chatgpt|gpt-?4|claude\s+gen|todo\s*:\s*replace)",
    re.IGNORECASE,
)


@dataclass
class CellNum:
    raw: str
    value: float
    decimals: int
    is_bold: bool
    std: float | None = None


@dataclass
class ParsedTable:
    file_rel: str
    line_no: int
    caption: str
    headers: list[str]
    rows: list[tuple[str, list[CellNum | None]]] = field(default_factory=list)


def _strip_latex(text: str) -> str:
    text = re.sub(r"\\(textbf|underline|emph|textit|mathbf|mathrm|text)\{([^}]*)\}", r"\2", text)
    text = re.sub(r"\\color\{[^}]*\}", "", text)
    text = re.sub(r"\\cellcolor(\[[^\]]*\])?\{[^}]*\}", "", text)
    text = text.replace("$", "").replace("\\%", "%").replace("~", " ")
    return re.sub(r"\s+", " ", text).strip()


def _parse_numeric_cell(cell_raw: str) -> CellNum | None:
    is_bold = bool(re.search(r"\\(textbf|mathbf|bf)\b", cell_raw))
    cleaned = _strip_latex(cell_raw)
    m = re.match(
        r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:%|(?:\\pm|±|\+/-)\s*(\d+(?:\.\d+)?))?\s*$",
        cleaned,
    )
    if not m:
        return None
    val_str = m.group(1)
    decimals = len(val_str.split(".")[1]) if "." in val_str else 0
    std_val = float(m.group(2)) if m.group(2) else None
    return CellNum(
        raw=val_str,
        value=float(val_str),
        decimals=decimals,
        is_bold=is_bold,
        std=std_val,
    )


def _parse_latex_tables_from_text(file_rel: str, text: str) -> list[ParsedTable]:
    tables: list[ParsedTable] = []
    lines = text.splitlines()
    uncommented = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in lines)

    tab_re = re.compile(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", re.DOTALL)
    for m in tab_re.finditer(uncommented):
        start_pos = m.start()
        line_no = uncommented[:start_pos].count("\n") + 1
        ctx = uncommented[max(0, start_pos - 600) : min(len(uncommented), m.end() + 600)]
        cap_m = re.search(r"\\caption\{([^}]{1,300})\}", ctx)
        caption = _strip_latex(cap_m.group(1)) if cap_m else f"Table@{line_no}"

        body = m.group(0)
        body = re.sub(r"^\\begin\{tabular\*?\}(?:\[[^\]]*\])?(?:\{[^}]*\})?\{[^}]*\}", "", body)
        body = re.sub(r"\\end\{tabular\*?\}$", "", body)
        raw_rows = re.split(r"\\\\(?:\s*\[[^\]]*\])?", body)

        headers: list[str] = []
        parsed_rows: list[tuple[str, list[CellNum | None]]] = []

        for r_str in raw_rows:
            r_clean = re.sub(
                r"\\(toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\})",
                "",
                r_str,
            ).strip()
            if not r_clean or "&" not in r_clean:
                continue
            cols = [c.strip() for c in r_clean.split("&")]
            nums = [_parse_numeric_cell(c) for c in cols[1:]]
            numeric_cnt = sum(1 for x in nums if x is not None)
            if numeric_cnt == 0:
                headers = [_strip_latex(c) for c in cols]
            else:
                row_label = _strip_latex(cols[0])
                parsed_rows.append((row_label, nums))

        if parsed_rows:
            tables.append(
                ParsedTable(
                    file_rel=file_rel,
                    line_no=line_no,
                    caption=caption,
                    headers=headers,
                    rows=parsed_rows,
                )
            )
    return tables


def _classify_metric(col_header: str, caption: str) -> str:
    combined = f"{col_header} {caption}".lower()
    if any(k in combined for k in CONTINUOUS_HINTS):
        return "CONTINUOUS"
    if any(k in combined for k in DISCRETE_HINTS):
        return "DISCRETE_RATIO"
    return "DISCRETE_RATIO"


def _check_grim_possible(val: float, decimals: int, n_samples: int) -> bool:
    if n_samples <= 0:
        return True
    scale = 100.0 if val > 1.0 else 1.0
    half_ulp = 0.5 * (10 ** (-decimals))
    k_est = round((val / scale) * n_samples)
    reconstructed = (k_est / n_samples) * scale
    return abs(reconstructed - val) <= half_ulp + 1e-9


def _check_comments(file_rel: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        m_cmt = re.search(r"(?<!\\)%(.*)$", line)
        if not m_cmt:
            continue
        cmt = m_cmt.group(1)
        if SUSPICIOUS_COMMENT_RE.search(cmt):
            findings.append(
                Finding(
                    category="tex_comment",
                    severity=Severity.MEDIUM,
                    title="LaTeX 注释中发现疑似占位图/合成数据标记",
                    location=f"{file_rel}:{idx}",
                    evidence=f"注释内容: `{cmt.strip()[:120]}`",
                    suggestion="核实对应段落或图表是否已替换为真实实验结果。",
                )
            )
    return findings


def _check_table_internal(tb: ParsedTable, cfg: ProjectConfig) -> list[Finding]:
    findings: list[Finding] = []
    loc = f"{tb.file_rel}:{tb.line_no} ({tb.caption[:40]})"
    num_cols = max((len(r[1]) for r in tb.rows), default=0)
    col_headers = tb.headers[1:] if len(tb.headers) > 1 else [f"Col{i+1}" for i in range(num_cols)]

    avg_col_idxs = [
        i for i, h in enumerate(col_headers) if re.search(r"\b(avg|mean|average)\b", h, re.I)
    ]
    for avg_idx in avg_col_idxs:
        for row_name, cells in tb.rows:
            if avg_idx >= len(cells) or cells[avg_idx] is None:
                continue
            reported = cells[avg_idx]
            others = [
                c.value for j, c in enumerate(cells)
                if j != avg_idx and j < avg_idx and c is not None
            ]
            if len(others) < 2:
                continue
            calc = float(np.mean(others))
            tol = max(0.5 * (10 ** (-reported.decimals)) * 2.5, 0.02)
            if abs(calc - reported.value) > tol:
                findings.append(
                    Finding(
                        category="table_forensics",
                        severity=Severity.HIGH,
                        title="表格 Avg/Mean 均值与该行各列算术平均不符",
                        location=loc,
                        evidence=(
                            f"行 `{row_name}` 标注 Avg={reported.value}，"
                            f"但前 {len(others)} 列实际均值为 {calc:.4f} (差值 {abs(calc - reported.value):.4f})。"
                        ),
                        suggestion="检查是否手动修改了该行某个单元格却未同步重算均值，或存在录数错误。",
                    )
                )

    for c_idx in range(num_cols):
        col_cells = [
            (r_name, cells[c_idx])
            for r_name, cells in tb.rows
            if c_idx < len(cells) and cells[c_idx] is not None
        ]
        if len(col_cells) < 3:
            continue

        h_name = col_headers[c_idx] if c_idx < len(col_headers) else f"Col{c_idx+1}"
        vals = [c.value for _, c in col_cells]
        min_v, max_v = min(vals), max(vals)

        for r_name, c in col_cells:
            if c.is_bold and (c.value < max_v - 1e-6) and (c.value > min_v + 1e-6):
                findings.append(
                    Finding(
                        category="table_forensics",
                        severity=Severity.MEDIUM,
                        title="表格加粗高亮值既非该列最大也非最小",
                        location=loc,
                        evidence=(
                            f"列 `{h_name}` 中行 `{r_name}` 被加粗为 {c.value}，"
                            f"但该列范围为 [{min_v}, {max_v}]。"
                        ),
                        suggestion="核查是否修改了数值但忘记更新最优标记，或存在多组分区表头。",
                    )
                )

        known_n = cfg.dataset_sample_sizes.get(h_name.lower().strip())
        if known_n:
            bad_grim = [
                f"{rn}={c.raw}"
                for rn, c in col_cells
                if c.decimals >= 2 and not _check_grim_possible(c.value, c.decimals, known_n)
            ]
            if bad_grim:
                findings.append(
                    Finding(
                        category="table_forensics",
                        severity=Severity.HIGH,
                        title=f"数值违背已知样本量 N={known_n} 的离散可行性约束 (GRIM)",
                        location=loc,
                        evidence=f"列 `{h_name}` 中以下数值在 N={known_n} 下数学不可达: {', '.join(bad_grim[:5])}",
                        suggestion="核实是否使用了多随机种子平均（可在配置中填 N*M），或存在手工改数。",
                    )
                )

        metric_kind = _classify_metric(h_name, tb.caption)
        max_dec = max(c.decimals for _, c in col_cells)
        if max_dec >= 2 and len(col_cells) >= 6:
            same_dec_cells = [(rn, c) for rn, c in col_cells if c.decimals == max_dec]
            last_digits = [int(c.raw[-1]) for _, c in same_dec_cells]

            if metric_kind == "DISCRETE_RATIO" and len(same_dec_cells) >= 8:
                on_05 = [d in (0, 5) for d in last_digits]
                on_even = [d % 2 == 0 for d in last_digits]
                if 0.85 <= (sum(on_05) / len(on_05)) < 1.0:
                    outliers = [
                        f"{rn}={c.raw}" for (rn, c), ok in zip(same_dec_cells, on_05) if not ok
                    ]
                    if 1 <= len(outliers) <= 2:
                        findings.append(
                            Finding(
                                category="table_forensics",
                                severity=Severity.MEDIUM,
                                title="离散比例指标列中出现打破 0/5 离散网格的孤立数值",
                                location=loc,
                                evidence=(
                                    f"列 `{h_name}` 中 {sum(on_05)}/{len(on_05)} 个数值末位落在 {{0,5}} 网格，"
                                    f"唯独 {', '.join(outliers)} 偏离网格。"
                                ),
                                suggestion="检查这几个孤立值是否来自不同样本量/种子数，或被人工修改过。",
                            )
                        )
                elif 0.88 <= (sum(on_even) / len(on_even)) < 1.0:
                    outliers = [
                        f"{rn}={c.raw}" for (rn, c), ok in zip(same_dec_cells, on_even) if not ok
                    ]
                    if 1 <= len(outliers) <= 2:
                        findings.append(
                            Finding(
                                category="table_forensics",
                                severity=Severity.MEDIUM,
                                title="离散比例指标列中出现打破偶数网格的孤立数值",
                                location=loc,
                                evidence=(
                                    f"列 `{h_name}` 中 {sum(on_even)}/{len(on_even)} 个数值末位为偶数，"
                                    f"唯独 {', '.join(outliers)} 为奇数。"
                                ),
                                suggestion="核实该列是否由固定 N*M 产生（如 N=1000, M=5），并确认异常项来源。",
                            )
                        )

            elif metric_kind == "CONTINUOUS" and len(same_dec_cells) >= 20:
                counts = [last_digits.count(d) for d in range(10)]
                _, p_val = chisquare(counts)
                if p_val < 0.001:
                    findings.append(
                        Finding(
                            category="table_forensics",
                            severity=Severity.LOW,
                            title="连续型指标列末位数字分布显著偏离均匀分布",
                            location=loc,
                            evidence=f"列 `{h_name}` (n={len(same_dec_cells)}) 末位数字卡方检验 p={p_val:.2e}。",
                            suggestion="确认是否经过前置粗粒度截断，或存在人工编造/取整偏好。",
                        )
                    )

    p_idx = next((i for i, h in enumerate(col_headers) if re.fullmatch(r"p|prec\.?|precision", h.strip(), re.I)), None)
    r_idx = next((i for i, h in enumerate(col_headers) if re.fullmatch(r"r|rec\.?|recall", h.strip(), re.I)), None)
    f_idx = next((i for i, h in enumerate(col_headers) if re.fullmatch(r"f1|f1-score|f-score", h.strip(), re.I)), None)
    if p_idx is not None and r_idx is not None and f_idx is not None:
        for r_name, cells in tb.rows:
            if max(p_idx, r_idx, f_idx) < len(cells):
                cp, cr, cf = cells[p_idx], cells[r_idx], cells[f_idx]
                if cp and cr and cf and (cp.value + cr.value) > 0:
                    calc_f1 = 2 * cp.value * cr.value / (cp.value + cr.value)
                    thresh = 0.15 if cf.value > 1 else 0.005
                    if abs(calc_f1 - cf.value) > thresh:
                        findings.append(
                            Finding(
                                category="table_forensics",
                                severity=Severity.HIGH,
                                title="Precision / Recall / F1 代数关系不闭合",
                                location=loc,
                                evidence=(
                                    f"行 `{r_name}`: P={cp.value}, R={cr.value} 推导 F1={calc_f1:.4f}，"
                                    f"但表内标注 F1={cf.value}。"
                                ),
                                suggestion="若为 Macro-F1（非由宏 P/R 算得）可忽略；若为标准二分类/Micro F1 请立即核查。",
                            )
                        )

    for i in range(len(tb.rows)):
        name_a, cells_a = tb.rows[i]
        for j in range(i + 1, len(tb.rows)):
            name_b, cells_b = tb.rows[j]
            m_len = min(len(cells_a), len(cells_b))
            mantissa_hits = 0
            deltas: list[float] = []
            for k in range(m_len):
                ca, cb = cells_a[k], cells_b[k]
                if ca is None or cb is None:
                    continue
                deltas.append(round(cb.value - ca.value, 6))
                if ca.decimals >= 2 and cb.decimals >= 2:
                    int_a, frac_a = ca.raw.split(".")
                    int_b, frac_b = cb.raw.split(".")
                    if frac_a[-2:] == frac_b[-2:] and int_a != int_b:
                        mantissa_hits += 1

            if mantissa_hits >= 4:
                findings.append(
                    Finding(
                        category="table_forensics",
                        severity=Severity.HIGH,
                        title="不同方法行之间出现区块级小数尾数碰撞",
                        location=loc,
                        evidence=(
                            f"行 `{name_a}` 与 `{name_b}` 在 {mantissa_hits} 列上整数位不同但末两位小数完全一致。"
                        ),
                        suggestion="重点排查是否直接拷贝了基线行并手工平移整数位。",
                    )
                )

            if len(deltas) >= 4:
                non_zero = [d for d in deltas if abs(d) > 1e-6]
                if len(non_zero) >= 4 and float(np.std(non_zero)) < 1e-4:
                    findings.append(
                        Finding(
                            category="table_forensics",
                            severity=Severity.HIGH,
                            title="不同方法行之间存在异常恒定的常量差值",
                            location=loc,
                            evidence=(
                                f"行 `{name_a}` 与 `{name_b}` 在 {len(non_zero)} 列上差值完全恒定为 {non_zero[0]}。"
                            ),
                            suggestion="高度疑似人工统一加减固定偏移量，请核查原始实验记录。",
                        )
                    )

    return findings


def _check_cross_table_consistency(tables: list[ParsedTable]) -> list[Finding]:
    findings: list[Finding] = []
    registry: dict[tuple[str, str], list[tuple[float, str, str, str]]] = {}

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    for tb in tables:
        if len(tb.headers) < 2:
            continue
        col_headers = tb.headers[1:]
        loc = f"{tb.file_rel}:{tb.line_no}"
        for r_name, cells in tb.rows:
            nm = _norm(r_name)
            if not nm or nm in {"avg", "mean", "std", "total", "baseline"}:
                continue
            for idx, c in enumerate(cells):
                if c is None or idx >= len(col_headers):
                    continue
                nc = _norm(col_headers[idx])
                if not nc or len(nc) < 3 or nc in {"avg", "mean", "acc", "f1", "auc", "loss"}:
                    continue
                registry.setdefault((nm, nc), []).append((c.value, loc, r_name, col_headers[idx]))

    for (_, _), entries in registry.items():
        if len(entries) < 2:
            continue
        distinct_locs = {e[1] for e in entries}
        if len(distinct_locs) < 2:
            continue
        vals = [e[0] for e in entries]
        if max(vals) - min(vals) > 0.05 and (max(vals) / max(abs(min(vals)), 1e-6) < 5.0):
            detail = "; ".join(f"{e[1]}={e[0]}" for e in entries[:4])
            findings.append(
                Finding(
                    category="table_forensics",
                    severity=Severity.HIGH,
                    title="跨表格同一方法在同一数据集上的数值不一致",
                    location=f"{entries[0][1]} <-> {entries[1][1]}",
                    evidence=f"方法 `{entries[0][2]}` 在列 `{entries[0][3]}` 上出现冲突值: {detail}",
                    suggestion="检查主实验表与消融/参数表是否同步更新，排除手动改数漏改联动表。",
                )
            )
    return findings


def analyze_latex_tables(
    workspace: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], int, int]:
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    tex_files = [
        p for p in workspace.rglob("*.tex") if not cfg.is_ignored(str(p.relative_to(workspace)))
    ]
    all_tables: list[ParsedTable] = []

    for tex_path in tex_files:
        rel = str(tex_path.relative_to(workspace))
        text = tex_path.read_text(encoding="utf-8", errors="ignore")
        findings.extend(_check_comments(rel, text))
        tbs = _parse_latex_tables_from_text(rel, text)
        all_tables.extend(tbs)
        for tb in tbs:
            findings.extend(_check_table_internal(tb, cfg))

    findings.extend(_check_cross_table_consistency(all_tables))

    # 全面险胜检测（跨表聚合，纯内部计算，抓「处处险胜所有基线」模式）
    from .sweeping_win import detect_sweeping_win

    findings.extend(detect_sweeping_win(all_tables, cfg))

    # 分数操纵检测（纯内部算术：Avg 篡改 / 整数偏移 / 精确减 0.1，对标 ETH Manipulated Scores）
    from .score_manipulation import detect_score_manipulation

    findings.extend(detect_score_manipulation(all_tables, cfg))

    # 统计显著性检验（Benford 首位数字 + 末位数字分布，防「险胜」硬核版）
    from .statistical_forensics import detect_benford, detect_last_digit

    findings.extend(detect_benford(all_tables))
    findings.extend(detect_last_digit(all_tables))

    return findings, len(tex_files), len(all_tables)
