"""统计检验可行性核验（statistical feasibility）。

把今天人工复算 p 值下限的手法固化成引擎自动项：
  - 从 PDF / TeX 全文抽取 p 值表述及上下文
  - 若上下文出现 Wilcoxon 符号秩检验与样本量 n，按双侧精确检验理论下限
    p_min = 2 / 2^n 核验；低于该下限须注明使用正态近似并核对适用性
  - 捕获 p<=0 / p>1 等非法值、以及无检验说明的极小 p 值
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Finding, Severity

# 支持 5.31e-4 / 5.31×10^{-4} / 5.31 \times 10^{-4} / 0.000531
_P_VAL_RE = re.compile(
    r"(?i)(?<![\w.])(?:p|pvalue|p-value)\s*(?:[<>=≤≥]|\\leq|\\geq|=)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:[eE]([-+]?\d+)|(?:\\times|×|x)\s*10\^\{?([-+]?\d+)\}?)?"
)
_WILCOXON_RE = re.compile(r"(?i)wilcoxon|signed[\s\-]?rank|符号秩")
# 样本量只认「n=N」或「N pairs/samples/instances/runs/subjects」；刻意排除 datasets
# （数据集数≠符号秩检验的成对样本量 n，如「10 datasets」会被误当成 n=10）。
_N_RE = re.compile(r"(?i)\bn\s*=\s*(\d{1,4})\b|\b(\d{1,4})\s+(?:pairs|samples|instances|runs|subjects)\b")


def _sources(workspace: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".tex":
            try:
                out.append((str(path.relative_to(workspace)), path.read_text(encoding="utf-8", errors="ignore")))
            except Exception:
                continue
        elif path.suffix.lower() == ".pdf":
            try:
                import pymupdf

                doc = pymupdf.open(path)
                text = "\n".join(page.get_text("text") for page in doc)
                doc.close()
                out.append((str(path.relative_to(workspace)), text))
            except Exception:
                continue
    return out


def _parse_p_value(m: re.Match) -> float | None:
    try:
        base = float(m.group(1))
        if m.group(2) is not None:
            return base * (10.0 ** int(m.group(2)))
        if m.group(3) is not None:
            return base * (10.0 ** int(m.group(3)))
        return base
    except (ValueError, OverflowError):
        return None


def analyze_statistical_feasibility(workspace: Path) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, float, str]] = set()
    for loc, text in _sources(workspace):
        for m in _P_VAL_RE.finditer(text):
            p = _parse_p_value(m)
            if p is None:
                continue
            ctx = text[max(0, m.start() - 200) : min(len(text), m.end() + 120)]
            key = (loc, p, m.group(0)[:40])
            if key in seen:
                continue
            seen.add(key)

            if p <= 0 or p > 1:
                findings.append(
                    Finding(
                        category="statistical_feasibility",
                        severity=Severity.HIGH,
                        title=f"非法 p 值：{p:g}",
                        location=loc,
                        evidence=f"原文片段：...{ctx.strip()[:220]}...",
                        suggestion="p 值必须落在 (0, 1] 区间，核对排版或计算错误。",
                    )
                )
                continue

            wilcoxon = bool(_WILCOXON_RE.search(ctx))
            n_match = _N_RE.search(ctx)
            n = int(n_match.group(1) or n_match.group(2)) if n_match else None
            if wilcoxon and n and 2 <= n <= 30:
                p_min = 2.0 / (2 ** n)
                if p < p_min * 0.999:
                    findings.append(
                        Finding(
                            category="statistical_feasibility",
                            severity=Severity.HIGH,
                            title=f"p={p:.3e} 低于 n={n} 的 Wilcoxon 双侧精确检验理论下限 {p_min:.3e}",
                            location=loc,
                            evidence=(
                                f"n={n} 时双侧符号秩精确检验的最小可能 p 为 2/2^{n}={p_min:.3e}，"
                                f"表中 {p:.3e} 低 {p_min/p:.1f} 倍。若使用正态近似须明确注明并核对小样本适用性；"
                                f"原文片段：...{ctx.strip()[:220]}..."
                            ),
                            suggestion="要求作者提供检验实现与原始差值样本，核对精确检验/正态近似口径。",
                            extra={"p": p, "n": n, "exact_min_p": p_min},
                        )
                    )
            elif p < 1e-6 and not wilcoxon:
                findings.append(
                    Finding(
                        category="statistical_feasibility",
                        severity=Severity.MEDIUM,
                        title=f"极小 p 值 {p:.3e} 缺少检验方法说明",
                        location=loc,
                        evidence=f"上下文未识别到具体检验方法与样本量；原文片段：...{ctx.strip()[:200]}...",
                        suggestion="核对检验方法、样本量与多重比较校正，确认 p 值计算口径。",
                        extra={"p": p},
                    )
                )
    return findings
