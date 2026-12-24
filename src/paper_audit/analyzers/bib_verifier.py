from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import httpx

from ..config import ProjectConfig
from ..models import Finding, Severity


def _parse_bib_entries(bib_path: Path) -> list[dict[str, str]]:
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries = re.split(r"(?=@\w+\s*\{)", text)
    parsed: list[dict[str, str]] = []
    for block in entries:
        m_key = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", block)
        if not m_key:
            continue
        m_title = re.search(r"\btitle\s*=\s*[\{\"](.+?)[\}\"]\s*,?", block, re.I | re.S)
        m_year = re.search(r"\byear\s*=\s*[\{\"]?(\d{4})[\}\"]?", block, re.I)
        m_author = re.search(r"\bauthor\s*=\s*[\{\"](.+?)[\}\"]\s*,?", block, re.I | re.S)
        m_venue = re.search(
            r"\b(?:booktitle|journal)\s*=\s*[\{\"](.+?)[\}\"]\s*,?", block, re.I | re.S
        )
        if m_title:
            parsed.append(
                {
                    "loc": str(bib_path),
                    "key": m_key.group(1),
                    "title": re.sub(r"[\{\}\s]+", " ", m_title.group(1)).strip(),
                    "year": m_year.group(1) if m_year else "",
                    "authors": re.sub(r"[\{\}\s]+", " ", m_author.group(1)).strip() if m_author else "",
                    "venue": re.sub(r"[\{\}\s]+", " ", m_venue.group(1)).strip() if m_venue else "",
                }
            )
    return parsed


def _parse_pdf_references(workspace: Path) -> list[dict[str, str]]:
    """从 PDF 全文的 REFERENCES 段粗解析编号引文（标题/年份/首作者/出处）。"""
    import pymupdf

    out: list[dict[str, str]] = []
    for pdf_path in sorted(workspace.rglob("*.pdf")):
        try:
            doc = pymupdf.open(pdf_path)
            text = "\n".join(page.get_text("text") for page in doc)
            doc.close()
        except Exception:
            continue
        m = list(re.finditer(r"(?im)^\s*(?:REFERENCES|References|BIBLIOGRAPHY)\s*$", text))
        if not m:
            continue
        ref_text = text[m[-1].end():]
        # 按 [n] 开头的条目切块
        blocks = re.split(r"(?m)^\s*\[(\d+)\]\s*", ref_text)
        for i in range(1, len(blocks) - 1, 2):
            num, body = blocks[i], re.sub(r"\s+", " ", blocks[i + 1]).strip()
            if len(body) < 20:
                continue
            years = re.findall(r"\b(?:19|20)\d{2}\b", body)
            year = years[-1] if years else ""
            # 标题优先取引号内；否则取句点分隔中最长、含空格最多的片段
            quoted = re.findall(r'["“]([^"”]{10,200})["”]', body)
            if quoted:
                title = max(quoted, key=len).strip()
            else:
                parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z])", body) if len(p.strip()) > 10]
                title = max(parts, key=lambda s: len(s.split())) if parts else ""
                title = title.strip(" .,")
            authors = body.split(".", 1)[0].strip()[:150] if "." in body else ""
            # 出处：标题之后、年份之前的片段（粗近似）
            venue = ""
            if title and title in body:
                tail = body.split(title, 1)[1].strip(" .,")
                if year:
                    tail = tail.split(year, 1)[0].strip(" .,")
                venue = tail[:120]
            out.append(
                {
                    "loc": f"{pdf_path.name}:[Ref {num}]",
                    "key": f"ref{num}",
                    "title": _clean_pdf_title(title),
                    "year": year,
                    "authors": authors,
                    "venue": venue,
                }
            )
    return out


def _clean_pdf_title(title: str) -> str:
    """修复 PDF 文本提取常见的连字符断词、连字与尾标点。"""
    t = title.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    t = re.sub(r"([a-z])-\s+([a-z])", r"\1\2", t)  # clas- sification -> classification
    return t.strip(" .,;:")


def _title_similarity(a: str, b: str) -> float:
    na = re.sub(r"[^a-z0-9 ]", "", _clean_pdf_title(a).lower())
    nb = re.sub(r"[^a-z0-9 ]", "", _clean_pdf_title(b).lower())
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _norm_tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


def _first_author_surname(authors: str) -> str:
    if not authors:
        return ""
    first = re.split(r"[;,]", authors)[0].strip()
    first = re.sub(r"^[A-Z]\.\s*", "", first)
    toks = re.findall(r"[A-Za-z\-']+", first)
    return toks[-1].lower() if toks else ""


def _candidate_fields(item: dict[str, Any], source: str) -> tuple[str, str, str]:
    if source == "openalex":
        authors = item.get("authorships") or []
        first = ""
        if authors and isinstance(authors[0], dict):
            first = ((authors[0].get("author") or {}).get("display_name")) or ""
        loc = item.get("primary_location") or {}
        venue = ((loc.get("source") or {}).get("display_name")) or (item.get("host_venue") or {}).get("display_name") or ""
        return first, str(item.get("publication_year") or ""), str(venue or "")
    # crossref
    authors = item.get("author") or []
    first = ""
    if authors and isinstance(authors[0], dict):
        first = " ".join([authors[0].get("given", ""), authors[0].get("family", "")]).strip()
    date_parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
    year = str(date_parts[0]) if date_parts else ""
    ct = item.get("container-title") or []
    venue = str(ct[0]) if ct else ""
    return first, year, venue


def _verify_entries(
    entries: list[dict[str, str]],
    offline: bool,
    max_check: int,
    cfg: ProjectConfig | None,
    label: str,
) -> tuple[list[Finding], int]:
    cfg = cfg or ProjectConfig()
    sim_thresh = cfg.threshold("bib_title_similarity")
    findings: list[Finding] = []
    if offline or not entries:
        return findings, len(entries)

    to_check = entries[:max_check]
    if len(entries) > max_check:
        findings.append(
            Finding(
                category="bib_verifier",
                severity=Severity.INFO,
                title=f"{label}仅核验前 {max_check} 条（共 {len(entries)} 条）",
                location=label,
                evidence="受 max_check 上限约束，其余条目未联网核验。",
                suggestion="提高 .paperaudit.yml 的 bib_max_check 或分批核验。",
            )
        )

    errors = 0
    with httpx.Client(
        timeout=10.0, headers={"User-Agent": "paper-audit/0.3 (mailto:audit@example.org)"}
    ) as client:
        for ent in to_check:
            title, year, authors, venue = (
                _clean_pdf_title(ent["title"]), ent["year"], ent["authors"], ent["venue"]
            )
            if len(title) < 8:
                continue  # 标题解析失败的条目不误报
            best_sim = 0.0
            best_eval: dict[str, object] | None = None
            surname = _first_author_surname(authors)

            def _eval(ca: str, cy: str, cv: str, sim: float) -> dict[str, object]:
                ca_surname = _first_author_surname(ca)
                am = bool(surname and ca_surname and surname == ca_surname)
                vm = bool(venue and cv and (_norm_tokens(venue) & _norm_tokens(cv)))
                ac = bool(surname and ca_surname and surname != ca_surname)
                try:
                    ydiff = abs(int(year) - int(cy)) if (year and cy) else None
                except ValueError:
                    ydiff = None
                ym = ydiff is not None and ydiff <= 1
                yc = ydiff is not None and ydiff > 1
                return {"author_match": am, "year_match": ym, "venue_match": vm,
                        "author_conflict": ac, "year_conflict": yc, "title_sim": sim}

            try:
                r = client.get(
                    "https://api.openalex.org/works",
                    params={
                        "search": title,
                        "per-page": 5,
                        "select": "title,publication_year,authorships,primary_location",
                    },
                )
                oa_failed = r.status_code == 429 or r.status_code >= 500
                if r.status_code == 200:
                    for item in r.json().get("results", []):
                        sim = _title_similarity(title, item.get("title") or "")
                        if sim > best_sim:
                            best_sim = sim
                        if sim >= sim_thresh:
                            ca, cy, cv = _candidate_fields(item, "openalex")
                            ev = _eval(ca, cy, cv, sim)
                            if best_eval is None or sim > float(best_eval["title_sim"]):
                                best_eval = ev
                # 只要 OpenAlex 未给出确证匹配，就用 Crossref 兜底（独立源，互不依赖）
                cr_failed = False
                if best_eval is None:
                    r2 = client.get(
                        "https://api.crossref.org/works",
                        params={"query.title": title, "rows": 5, "select": "title,author,published,container-title"},
                    )
                    cr_failed = r2.status_code == 429 or r2.status_code >= 500
                    if r2.status_code == 200:
                        for item in r2.json().get("message", {}).get("items", []):
                            cand = (item.get("title") or [""])[0]
                            sim = _title_similarity(title, cand)
                            if sim > best_sim:
                                best_sim = sim
                            if sim >= sim_thresh:
                                ca, cy, cv = _candidate_fields(item, "crossref")
                                ev = _eval(ca, cy, cv, sim)
                                if best_eval is None or sim > float(best_eval["title_sim"]):
                                    best_eval = ev
                # 任一上游限流/故障且未命中 → 覆盖缺口，绝不判「未检索到」制造假 MEDIUM
                if best_eval is None and (oa_failed or cr_failed):
                    errors += 1
                    continue
            except Exception:
                errors += 1
                continue

            exact_title_hit = best_eval is not None
            identity_conflict = bool(
                best_eval and best_eval["author_conflict"] and best_eval["year_conflict"]
            )
            no_field_match = bool(
                best_eval
                and not (best_eval["author_match"] or best_eval["year_match"] or best_eval["venue_match"])
                and (year or authors or venue)
            )
            if exact_title_hit and (identity_conflict or no_field_match):
                findings.append(
                    Finding(
                        category="bib_verifier",
                        severity=Severity.HIGH,
                        title="引文标题命中真实文献，但作者/年份不符（疑似张冠李戴）",
                        location=ent["loc"],
                        evidence=(
                            f"标题: `{title}` ({year or 'N/A'})，作者: `{authors[:80] or 'N/A'}`，出处: `{venue[:80] or 'N/A'}`；"
                            f"OpenAlex/Crossref 中存在标题相似度 ≥{sim_thresh:.2f} 的文献，但首作者与年份均不匹配"
                            + ("（即使出处相同也应核对）" if identity_conflict else "，且出处亦不匹配")
                            + "。"
                        ),
                        suggestion="按标题检索原文，核对作者、年份、卷期页码是否挂错引用编号。",
                        extra={"title": title, "year": year, "authors": authors, "venue": venue},
                    )
                )
            elif not exact_title_hit:
                findings.append(
                    Finding(
                        category="bib_verifier",
                        severity=Severity.MEDIUM,
                        title="参考文献在 OpenAlex/Crossref 均未检索到匹配项（疑似幻觉引用或标题拼错）",
                        location=ent["loc"],
                        evidence=f"标题: `{title}` ({year or 'N/A'})，最高相似度仅 {best_sim:.2f}。",
                        suggestion="人工到 Google Scholar / arXiv 核实该文献是否真实存在。",
                    )
                )

    if errors:
        findings.append(
            Finding(
                category="bib_verifier",
                severity=Severity.INFO,
                title=f"{errors} 条引文因上游限流/网络异常未能核验",
                location=label,
                evidence="OpenAlex/Crossref 返回 429/5xx 或请求超时，已跳过这些条目，不代表核验通过（未记为「未检索到」）。",
                suggestion="联网后重跑；本条为覆盖度缺口提示，不是通过信号。",
            )
        )
    return findings, len(entries)


def analyze_bib_files(
    workspace: Path,
    offline: bool = False,
    max_check: int = 80,
    cfg: ProjectConfig | None = None,
) -> tuple[list[Finding], int]:
    entries: list[dict[str, str]] = []
    for bp in sorted(workspace.rglob("*.bib")):
        entries.extend(_parse_bib_entries(bp))
    return _verify_entries(entries, offline, max_check, cfg, "bib_verifier")


def analyze_pdf_references(
    workspace: Path,
    offline: bool = False,
    max_check: int = 80,
    cfg: ProjectConfig | None = None,
) -> tuple[list[Finding], int]:
    entries = _parse_pdf_references(workspace)
    return _verify_entries(entries, offline, max_check, cfg, "pdf_references")
