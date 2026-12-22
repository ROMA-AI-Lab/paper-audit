from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from ..config import ProjectConfig
from ..models import Finding, Severity

PLOT_LIBS = {"matplotlib", "seaborn", "plotly", "altair"}
RNG_CALLS = {
    "random", "randint", "uniform", "gauss", "normalvariate",
    "rand", "randn", "normal", "default_rng", "RandomState", "seed",
}
METRIC_LINE_RE = re.compile(
    r"(acc|accuracy|f1|auc|ndcg|recall|hit@|rmse|mae|loss|reward|score)\s*[:=]\s*[-+]?\d+(?:\.\d+)?",
    re.IGNORECASE,
)


def _analyze_python_file(py_path: Path, rel: str) -> list[Finding]:
    findings: list[Finding] = []
    source = py_path.read_text(encoding="utf-8", errors="ignore")
    if "@schematic" in source:
        return findings

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return findings

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])

    is_plot_script = bool(imports & PLOT_LIBS) or any(
        k in py_path.name.lower() for k in ("plot", "fig", "draw", "vis", "chart")
    )
    if not is_plot_script:
        return findings

    rng_lines: list[int] = []
    hardcoded_lists: list[tuple[int, int]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = (
                fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if fn_name in RNG_CALLS:
                rng_lines.append(getattr(node, "lineno", 0))
        elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 15:
            if all(
                isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                for e in node.elts
            ):
                hardcoded_lists.append((getattr(node, "lineno", 0), len(node.elts)))

    if rng_lines:
        findings.append(
            Finding(
                category="repo_ast",
                severity=Severity.HIGH,
                title="绘图脚本中检测到随机数生成函数调用",
                location=f"{rel} (行号: {sorted(set(rng_lines))[:8]})",
                evidence="该文件引入了绘图库，但同时调用了随机数接口。",
                suggestion="确认这些随机数是否仅用于采样/布局（如 t-SNE）；若用于生成曲线或抖动噪声，属于严重违规（示意图请在文件头注明 `# @schematic`）。",
            )
        )
    if hardcoded_lists:
        detail = ", ".join(f"L{ln}({sz}个数值)" for ln, sz in hardcoded_lists[:5])
        findings.append(
            Finding(
                category="repo_ast",
                severity=Severity.MEDIUM,
                title="绘图脚本中存在超长硬编码数值数组（未从实验结果文件读取）",
                location=rel,
                evidence=f"检测到硬编码数组: {detail}",
                suggestion="核查这些手工粘贴进脚本的数组来源，确认与原始实验日志一致。",
            )
        )
    return findings


def _extract_ipynb_digest(nb_path: Path, rel: str) -> dict[str, Any] | None:
    """提取 Jupyter Notebook 输出单元中残留的真实评测数值，供 Agent 与论文表格对账。"""
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    hits: list[str] = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            text_chunks = out.get("text", [])
            if isinstance(text_chunks, str):
                text_chunks = [text_chunks]
            for line in "".join(text_chunks).splitlines():
                if METRIC_LINE_RE.search(line):
                    hits.append(line.strip()[:120])
    if not hits:
        return None
    return {"file": rel, "sample_metrics": hits[:12]}


def analyze_repo(
    repo_dir: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], int, list[dict[str, Any]], list[str]]:
    """扫描任意结构的学生代码仓库：AST、Notebook 残余输出、关键文件索引。"""
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    skip_dirs = {"venv", ".venv", "__pycache__", "node_modules", ".git"}

    py_files = [
        p for p in repo_dir.rglob("*.py")
        if not any(part.startswith(".") or part in skip_dirs for part in p.parts)
        and not cfg.is_ignored(str(p.relative_to(repo_dir)))
    ]

    for py in py_files:
        rel = str(py.relative_to(repo_dir))
        if not cfg.is_schematic(rel):
            findings.extend(_analyze_python_file(py, rel))

    ipynb_digests: list[dict[str, Any]] = []
    for nb in repo_dir.rglob("*.ipynb"):
        if ".ipynb_checkpoints" in nb.parts:
            continue
        rel = str(nb.relative_to(repo_dir))
        if cfg.is_ignored(rel):
            continue
        digest = _extract_ipynb_digest(nb, rel)
        if digest:
            ipynb_digests.append(digest)

    key_exts = {".py", ".sh", ".yaml", ".yml", ".json", ".csv", ".md"}
    key_files = sorted(
        str(p.relative_to(repo_dir))
        for p in repo_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in key_exts
        and not any(part.startswith(".") or part in skip_dirs for part in p.parts)
    )[:120]

    if (repo_dir / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-list", "--count", "HEAD"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit() and int(res.stdout.strip()) == 1:
            findings.append(
                Finding(
                    category="repo_ast",
                    severity=Severity.INFO,
                    title="代码仓库仅包含 1 次单次提交记录（可能是浅克隆或整理后一次性上传）",
                    location=str(repo_dir.name),
                    evidence="commit count = 1",
                    suggestion="若为匿名化整理库属正常；内部审核可向学生索要开发分支记录。",
                )
            )

    return findings, len(py_files), ipynb_digests, key_files
