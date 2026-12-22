from __future__ import annotations

import json
import re
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urljoin

import httpx

from .analyzers.vector_prng import analyze_corpus_pdfs, analyze_vector_pdfs_and_tikz
from .models import Severity

ETH_BLOG_URL = "https://www.sri.inf.ethz.ch/blog/iclr2027-irregularities"
OPENREVIEW_API2 = "https://api2.openreview.net/notes"

# 保底已知核验清单（脚本会优先在线抓取 ETH 博客完整最新 65 篇列表，解析不全时自动合并兜底）
FALLBACK_CASES: list[dict[str, str | int]] = [
    {"number": 16789, "forum_id": "pIJ0FMoWhq", "short_name": "Agent-Reflex", "category": "Random Numbers", "status": "Accepted"},
    {"number": 40652, "forum_id": "", "short_name": "TRIAGE", "category": "Random Numbers", "status": "Accepted"},
    {"number": 39831, "forum_id": "", "short_name": "AIS-Bench", "category": "Random Numbers", "status": "Accepted"},
    {"number": 37930, "forum_id": "", "short_name": "BRIDGE", "category": "Random Numbers", "status": "Accepted"},
    {"number": 18804, "forum_id": "", "short_name": "ENGRAM", "category": "Random Numbers", "status": "Accepted"},
    {"number": 15879, "forum_id": "", "short_name": "Task-State Agents (TSADB)", "category": "Random Numbers", "status": "Accepted"},
    {"number": 492, "forum_id": "", "short_name": "Privilege Distill.", "category": "Random Numbers", "status": "Accepted"},
]


@dataclass
class EthCase:
    forum_id: str = ""
    number: int | None = None
    short_name: str = ""
    title: str = ""
    category: str = "Unknown"
    status: str = "Unknown"
    pdf_path: str = ""
    curves_extracted: int = 0
    scatters_extracted: int = 0
    bands_extracted: int = 0
    detected_high: int = 0
    detected_medium: int = 0
    top_finding: str = ""
    elapsed_sec: float = 0.0
    error: str = ""


def _discover_eth_cases(client: httpx.Client) -> list[EthCase]:
    """
    自动解析 ETH SRI Lab ICLR 2027 博客页面及其引用的 JSON/JS 数据源，
    提取全部实锤 ICLR 2027 论文的 OpenReview forum_id、submission number 与类别。
    """
    cases_by_key: dict[str, EthCase] = {}

    def _upsert(forum_id: str = "", number: int | None = None, name: str = "", title: str = "", category: str = "", status: str = "") -> None:
        key = forum_id or (f"num_{number}" if number else "")
        if not key:
            return
        if key not in cases_by_key:
            cases_by_key[key] = EthCase(
                forum_id=forum_id,
                number=number,
                short_name=name or title[:40] or key,
                title=title,
                category=category or "Unknown",
                status=status or "Unknown",
            )
        else:
            c = cases_by_key[key]
            if forum_id and not c.forum_id:
                c.forum_id = forum_id
            if number and not c.number:
                c.number = number
            if name and (not c.short_name or c.short_name.startswith("num_")):
                c.short_name = name
            if title and not c.title:
                c.title = title
            if category and c.category == "Unknown":
                c.category = category
            if status and c.status == "Unknown":
                c.status = status

    resp = client.get(ETH_BLOG_URL)
    resp.raise_for_status()
    html = resp.text

    # 1. 从主 HTML 提取显式 OpenReview 链接与 #case-<forum_id> 锚点
    # 例: https://openreview.net/forum?id=pIJ0FMoWhq 或 id="case-pIJ0FMoWhq"
    for m in re.finditer(r'openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]{8,15})', html):
        fid = m.group(1)
        ctx = html[max(0, m.start() - 500) : min(len(html), m.end() + 500)]
        m_num = re.search(r'OpenReview\s*#\s*(\d{2,6})', ctx)
        num = int(m_num.group(1)) if m_num else None
        status = "Accepted" if re.search(r"Accepted at ICLR 2027", ctx, re.I) else "Submitted"
        _upsert(forum_id=fid, number=num, status=status)

    for m in re.finditer(r'id=["\']case-([A-Za-z0-9_-]{8,15})["\']', html):
        fid = m.group(1)
        ctx = html[m.start() : min(len(html), m.end() + 1200)]
        m_num = re.search(r'OpenReview\s*#\s*(\d{2,6})', ctx)
        m_h = re.search(r'<h[234][^>]*>([^<]{3,160})</h[234]>', ctx)
        cat = "Random Numbers"
        if re.search(r"copied\s+curve|multiplied\s+by", ctx, re.I):
            cat = "Copied Curves"
        elif re.search(r"baseline.*differ|manipulat", ctx, re.I):
            cat = "Manipulated Scores"
        elif re.search(r"sibling|duplicat", ctx, re.I):
            cat = "Duplicated Submissions"
        status = "Accepted" if re.search(r"Accepted at ICLR 2027", ctx, re.I) else "Submitted"
        _upsert(
            forum_id=fid,
            number=int(m_num.group(1)) if m_num else None,
            title=re.sub(r"\s+", " ", m_h.group(1)).strip() if m_h else "",
            category=cat,
            status=status,
        )

    # 2. 探测页面引用的外部 JSON / JS 数据包（静态博客常把 65 篇清单放在同目录 .json / .js 里）
    asset_urls = set(
        urljoin(ETH_BLOG_URL + "/", u)
        for u in re.findall(r'(?:src|href|fetch\(["\'])\s*=?\s*["\']([^"\']+\.(?:json|js))["\']', html)
        if "iclr" in u.lower() or "irreg" in u.lower() or "data" in u.lower() or "case" in u.lower()
    )
    for a_url in sorted(asset_urls):
        try:
            r = client.get(a_url, timeout=20.0)
            if r.status_code != 200:
                continue
            txt = r.text
            # 尝试作为 JSON 解析
            if a_url.endswith(".json"):
                data = r.json()
                rows = data if isinstance(data, list) else (
                    data.get("cases") or data.get("submissions") or data.get("papers") or []
                )
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    yr = row.get("year")
                    if yr and str(yr) != "2027":
                        continue
                    fid = str(row.get("id") or row.get("forum") or row.get("forum_id") or "")
                    num = row.get("number") or row.get("submission_number")
                    if fid or num:
                        _upsert(
                            forum_id=fid,
                            number=int(num) if str(num).isdigit() else None,
                            name=str(row.get("short_name") or row.get("name") or ""),
                            title=str(row.get("title") or ""),
                            category=str(row.get("category") or row.get("finding") or row.get("type") or ""),
                            status=str(row.get("status") or ""),
                        )
            else:
                for m in re.finditer(r'openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]{8,15})', txt):
                    _upsert(forum_id=m.group(1))
        except Exception:
            continue

    # 3. 合并兜底清单（按 forum_id 或 number 去重）
    existing_nums = {c.number for c in cases_by_key.values() if c.number}
    existing_fids = {c.forum_id for c in cases_by_key.values() if c.forum_id}
    for fb in FALLBACK_CASES:
        num = int(fb["number"]) if fb.get("number") else None
        fid = str(fb.get("forum_id") or "")
        if (fid and fid in existing_fids) or (num and num in existing_nums):
            continue
        _upsert(
            forum_id=fid,
            number=num,
            name=str(fb.get("short_name") or ""),
            category=str(fb.get("category") or "Random Numbers"),
            status=str(fb.get("status") or "Accepted"),
        )

    return list(cases_by_key.values())


def _resolve_forum_id_by_number(client: httpx.Client, number: int) -> tuple[str, str]:
    """通过 OpenReview API v2 用 ICLR 2027 submission number 反查 forum_id 和论文标题。"""
    for inv in (
        "ICLR.cc/2027/Conference/-/Submission",
        "ICLR.cc/2027/Conference/-/Blind_Submission",
    ):
        try:
            r = client.get(OPENREVIEW_API2, params={"invitation": inv, "number": number}, timeout=15.0)
            if r.status_code == 200:
                notes = r.json().get("notes", [])
                if notes:
                    n0 = notes[0]
                    fid = n0.get("forum") or n0.get("id") or ""
                    t_field = (n0.get("content") or {}).get("title")
                    title = t_field.get("value", "") if isinstance(t_field, dict) else str(t_field or "")
                    if fid:
                        return fid, title
        except Exception:
            continue
    return "", ""


def run_eth_benchmark(
    out_dir: Path,
    zip_out: Path | None = None,
    report_md: Path | None = None,
    report_html: Path | None = None,
    report_json: Path | None = None,
    max_papers: int | None = None,
    skip_download: bool = False,
) -> dict:
    """
    一键拉取 ETH ICLR 2027 实锤论文 PDF、可选打包为 zip，并批量运行 paper-audit 输出对比评测报告。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; paper-audit-benchmark/0.3)"}

    with httpx.Client(follow_redirects=True, timeout=45.0, headers=headers) as client:
        print(f"[1/4] 正在解析 ETH SRI Lab 博客清单: {ETH_BLOG_URL}")
        cases = _discover_eth_cases(client)
        if max_papers:
            cases = cases[:max_papers]
        print(f"      发现 {len(cases)} 篇 ICLR 2027 实锤候选论文。")

        print(f"[2/4] 正在从 OpenReview 批量下载 PDF 至 {out_dir} ...")
        for idx, c in enumerate(cases, start=1):
            if not c.forum_id and c.number:
                fid, title = _resolve_forum_id_by_number(client, c.number)
                c.forum_id = fid
                if title and not c.title:
                    c.title = title
                time.sleep(0.35)

            if not c.forum_id:
                c.error = f"未能解析 forum_id (number={c.number})"
                continue

            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", c.short_name or c.forum_id).strip("_")[:40]
            prefix = f"{c.number}_" if c.number else ""
            pdf_file = out_dir / f"{prefix}{c.forum_id}_{safe_name}.pdf"

            if pdf_file.exists() and pdf_file.stat().st_size > 10_000:
                c.pdf_path = str(pdf_file)
                continue
            if skip_download:
                c.error = "本地未找到 PDF 且开启了 --skip-download"
                continue

            dl_url = f"https://openreview.net/pdf?id={c.forum_id}"
            ok = False
            for attempt in range(3):
                try:
                    r = client.get(dl_url, timeout=60.0)
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        pdf_file.write_bytes(r.content)
                        c.pdf_path = str(pdf_file)
                        ok = True
                        break
                    if r.status_code == 429:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    c.error = f"HTTP {r.status_code}"
                    break
                except Exception as exc:
                    c.error = str(exc)[:100]
                    time.sleep(1.5)
            if ok:
                print(f"      ({idx}/{len(cases)}) ✅ 已下载: {pdf_file.name}")
                time.sleep(0.4)
            else:
                print(f"      ({idx}/{len(cases)}) ❌ 下载失败 ({c.forum_id}): {c.error}")

    # 可选打包所有已下载 PDF 为单个 ZIP
    downloaded_pdfs = sorted(p for p in out_dir.glob("*.pdf") if p.stat().st_size > 10_000)
    if zip_out and downloaded_pdfs:
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in downloaded_pdfs:
                zf.write(p, arcname=f"eth_iclr2027_pdfs/{p.name}")
        print(f"      📦 已打包 {len(downloaded_pdfs)} 篇 PDF 至 {zip_out}")

    # 逐篇运行 paper-audit v0.3 矢量/散点/误差带/篇内查重引擎
    print(f"[3/4] 正在对 {len(downloaded_pdfs)} 篇 PDF 逐篇运行 paper-audit v0.3 取证引擎...")
    for idx, c in enumerate(cases, start=1):
        if not c.pdf_path:
            continue
        t0 = time.time()
        # 在单文件临时视图目录中扫描，避免干扰其他文件
        pdf_p = Path(c.pdf_path)
        single_dir = out_dir / ".single_tmp"
        if single_dir.exists():
            for old in single_dir.iterdir():
                old.unlink()
        single_dir.mkdir(exist_ok=True)
        link_p = single_dir / pdf_p.name
        try:
            link_p.symlink_to(pdf_p.resolve())
        except Exception:
            link_p.write_bytes(pdf_p.read_bytes())

        findings, _, n_curves, n_scatters, n_bands = analyze_vector_pdfs_and_tikz(single_dir)
        link_p.unlink(missing_ok=True)

        c.elapsed_sec = round(time.time() - t0, 2)
        c.curves_extracted = n_curves
        c.scatters_extracted = n_scatters
        c.bands_extracted = n_bands
        highs = [f for f in findings if f.severity == Severity.HIGH]
        meds = [f for f in findings if f.severity == Severity.MEDIUM]
        c.detected_high = len(highs)
        c.detected_medium = len(meds)
        top = highs[0] if highs else (meds[0] if meds else None)
        c.top_finding = f"[{top.category}] {top.title} | {top.evidence[:90]}" if top else "未触发告警"
        mark = "🔴 HIT" if highs else ("🟡 WARN" if meds else "⚪ MISS")
        print(f"      ({idx}/{len(cases)}) {mark} | {c.short_name[:25]:<25} | curves={n_curves:<4} | {c.elapsed_sec}s")

    # 清理 .single_tmp
    single_dir = out_dir / ".single_tmp"
    if single_dir.exists():
        single_dir.rmdir()

    # 跨论文语料库查重（针对 Copied Curves & Duplicated Submissions）
    print("[4/4] 正在执行跨论文语料库曲线指纹比对 (corpus-scan)...")
    corpus_findings = analyze_corpus_pdfs(out_dir)

    # 汇总统计
    evaluated = [c for c in cases if c.pdf_path]
    hit_high = [c for c in evaluated if c.detected_high > 0]
    hit_any = [c for c in evaluated if (c.detected_high + c.detected_medium) > 0]

    lines = [
        "# 📊 ETH SRI Lab ICLR 2027 实锤集 vs. paper-audit v0.3.0 对比评测报告",
        "",
        "## 一、总体对比统计",
        f"- **ETH 清单解析数**: {len(cases)} 篇 | **成功下载并评测 PDF**: {len(evaluated)} 篇",
        f"- **单篇高危命中 (HIGH)**: `{len(hit_high)}/{len(evaluated)}` ({(len(hit_high)/max(len(evaluated),1))*100:.1f}%)",
        f"- **单篇任意告警命中 (HIGH+MEDIUM)**: `{len(hit_any)}/{len(evaluated)}` ({(len(hit_any)/max(len(evaluated),1))*100:.1f}%)",
        f"- **跨论文语料库查重命中 (Copied/Duplicated)**: `{len(corpus_findings)}` 对",
        "",
        "## 二、逐篇检测结果明细",
        "| # | 论文 / ID | ETH 类别 | 状态 | 矢量曲线/散点/带 | HIGH/MED | 耗时 | 核心命中结论 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for idx, c in enumerate(cases, start=1):
        verdict = "🔴" if c.detected_high else ("🟡" if c.detected_medium else ("❌未下" if not c.pdf_path else "⚪漏检"))
        label = f"{c.short_name} (`{c.forum_id or c.number}`)"
        stats = f"{c.curves_extracted}/{c.scatters_extracted}/{c.bands_extracted}"
        note = c.error if not c.pdf_path else c.top_finding.replace("|", "/")
        lines.append(
            f"| {idx} | {verdict} {label} | {c.category} | {c.status} | {stats} | "
            f"{c.detected_high}/{c.detected_medium} | {c.elapsed_sec}s | {note[:110]} |"
        )

    lines.extend(["", "## 三、跨论文语料库查重发现 (Copied Curves / Duplicated Submissions)"])
    if not corpus_findings:
        lines.append("- 未检测到跨论文矢量曲线复制。")
    else:
        for f in corpus_findings:
            lines.append(f"- **🔴 {f.title}**: {f.evidence}")

    md_text = "\n".join(lines)
    if report_md:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(md_text, encoding="utf-8")
    else:
        print("\n" + md_text)

    payload = {
        "evaluated": len(evaluated),
        "hit_high": len(hit_high),
        "hit_any": len(hit_any),
        "cases": [asdict(c) for c in cases],
        "corpus_findings": [f.to_dict() for f in corpus_findings],
    }
    if report_json:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if report_html:
        import html as html_lib
        report_html.parent.mkdir(parents=True, exist_ok=True)
        report_html.write_text(
            f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'/>"
            f"<title>ETH ICLR 2027 vs paper-audit v0.3</title>"
            f"<style>body{{font-family:-apple-system,sans-serif;max-width:1100px;margin:28px auto;padding:0 16px;line-height:1.5;}}"
            f"pre{{white-space:pre-wrap;background:#f9fafb;padding:16px;border:1px solid #e5e7eb;border-radius:6px;}}</style>"
            f"</head><body><pre>{html_lib.escape(md_text)}</pre></body></html>",
            encoding="utf-8",
        )

    return payload
