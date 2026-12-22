from __future__ import annotations

import difflib
import re
from pathlib import Path

import httpx

from ..models import Finding, Severity


def _parse_bib_entries(bib_path: Path) -> list[tuple[str, str, str]]:
    """轻量解析 .bib 条目，返回 (cite_key, title, year)。"""
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries = re.split(r"(?=@\w+\s*\{)", text)
    parsed: list[tuple[str, str, str]] = []
    for block in entries:
        m_key = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", block)
        if not m_key:
            continue
        m_title = re.search(r"\btitle\s*=\s*[\{\"](.+?)[\}\"]\s*,?", block, re.I | re.S)
        m_year = re.search(r"\byear\s*=\s*[\{\"]?(\d{4})[\}\"]?", block, re.I)
        if m_title:
            clean_title = re.sub(r"[\{\}\s]+", " ", m_title.group(1)).strip()
            parsed.append((m_key.group(1), clean_title, m_year.group(1) if m_year else ""))
    return parsed


def _title_similarity(a: str, b: str) -> float:
    na = re.sub(r"[^a-z0-9 ]", "", a.lower())
    nb = re.sub(r"[^a-z0-9 ]", "", b.lower())
    return difflib.SequenceMatcher(None, na, nb).ratio()


def analyze_bib_files(
    workspace: Path, offline: bool = False, max_check: int = 80
) -> tuple[list[Finding], int]:
    """调用 OpenAlex + Crossref 公开接口核验 .bib 文献真实性（仅发送标题，绝不上传正文）。"""
    findings: list[Finding] = []
    bib_files = list(workspace.rglob("*.bib"))
    all_entries: list[tuple[str, str, str, str]] = []

    for bp in bib_files:
        rel = str(bp.relative_to(workspace))
        for key, title, year in _parse_bib_entries(bp):
            all_entries.append((rel, key, title, year))

    if offline or not all_entries:
        return findings, len(all_entries)

    to_check = all_entries[:max_check]
    with httpx.Client(
        timeout=10.0, headers={"User-Agent": "paper-audit/0.1 (mailto:audit@example.org)"}
    ) as client:
        for rel, key, title, year in to_check:
            found = False
            best_sim = 0.0
            try:
                r = client.get(
                    "https://api.openalex.org/works",
                    params={"search": title, "per-page": 3, "select": "title,publication_year"},
                )
                if r.status_code == 200:
                    for item in r.json().get("results", []):
                        sim = _title_similarity(title, item.get("title") or "")
                        best_sim = max(best_sim, sim)
                        if sim >= 0.86:
                            found = True
                            break

                if not found:
                    r2 = client.get(
                        "https://api.crossref.org/works",
                        params={"query.title": title, "rows": 3, "select": "title"},
                    )
                    if r2.status_code == 200:
                        for item in r2.json().get("message", {}).get("items", []):
                            cand = (item.get("title") or [""])[0]
                            sim = _title_similarity(title, cand)
                            best_sim = max(best_sim, sim)
                            if sim >= 0.86:
                                found = True
                                break
            except Exception:
                continue

            if not found:
                findings.append(
                    Finding(
                        category="bib_verifier",
                        severity=Severity.MEDIUM,
                        title="参考文献在 OpenAlex/Crossref 均未检索到匹配项（疑似幻觉引用或标题拼错）",
                        location=f"{rel} (@{key})",
                        evidence=f"标题: `{title}` ({year or 'N/A'})，最高相似度仅 {best_sim:.2f}。",
                        suggestion="人工到 Google Scholar / arXiv 核实该文献是否真实存在。",
                    )
                )

    return findings, len(all_entries)
