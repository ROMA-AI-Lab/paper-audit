"""按需真值定位器（外部真值库 · 动态层）。

定位 baseline 源论文：识别 baseline 名 → 从 OpenAlex/Crossref/arXiv 定位源论文
（title / doi / venue / year）。数值真值（truth）需人工录入索引；本模块**不回填
数值真值**——「联网下载 PDF → 抽表格 → 对表」链路不稳定，容易因抽取错位造成误对表，
故明确不做，真值以人工录入为准。

设计原则：
- 静态索引 baselines.json 只存「实际对比过的」baseline，精简不囤积，且**只放用户私有
  路径**（可能含本人姓名/学生名/在投项目代号），绝不进公开包或公开仓库；
- 定位（OpenAlex/Crossref）复用了 bib_verifier 的检索思路；数值真值靠人工录入。
- 全部只读 + 本地回填定位信息，不对外。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import httpx

# 默认真值索引位置，解析优先级：
#   1) 环境变量 PAPER_AUDIT_TRUTH_INDEX
#   2) 用户配置 ~/.config/paper-audit/config.yaml 的 truth_index 键
#   3) 包内打包路径（包内只放 baselines.json.example 空模板，不含真实真值）
#
# 真值索引属个人私有数据（可能含本人姓名/学生名/在投项目代号），一律放用户级私有
# 路径，绝不打包进公开包或公开仓库。外部用户无配置时，load_index() 返回空结构，
# truth 对表自动跳过（诚实空转，不瞎报）。
def _resolve_index_path() -> Path:
    env = os.environ.get("PAPER_AUDIT_TRUTH_INDEX")
    if env:
        return Path(env).expanduser()
    try:
        from ..config import load_user_config

        cfg_path = (load_user_config() or {}).get("truth_index")
        if cfg_path:
            return Path(str(cfg_path)).expanduser()
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent / "data" / "truth_index" / "baselines.json"


DEFAULT_INDEX: Path = _resolve_index_path()

_USER_AGENT = "paper-audit/0.3 (mailto:audit@example.org)"


@dataclass
class TruthHit:
    """一次按需抓取的结果：某个 baseline 的真值定位 + 是否命中。"""

    method: str
    found: bool
    source: str = ""  # 命中来源：local_index / openalex / crossref / arxiv / none
    doi: str = ""
    arxiv_id: str = ""
    title: str = ""
    venue: str = ""
    year: str = ""
    note: str = ""
    truth_values: dict = field(default_factory=dict)  # 从源论文抽到的关键数值


def load_index(index_path: Path = DEFAULT_INDEX) -> dict:
    """加载本地真值索引；不存在则返回空结构。"""
    if not index_path.exists():
        return {"baselines": []}
    return json.loads(index_path.read_text(encoding="utf-8"))


def _norm(s: str) -> str:
    """归一化方法名，用于去重比对：去空格/小写/去常见后缀。"""
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    return s


def lookup_local(method: str, index: dict) -> dict | None:
    """在本地索引里查 baseline（按方法名归一化模糊匹配）。"""
    target = _norm(method)
    for b in index.get("baselines", []):
        if _norm(b.get("method", "")) == target:
            return b
    return None


def _openalex_search(title_or_name: str, client: httpx.Client, retries: int = 3) -> dict | None:
    """OpenAlex 按标题检索，返回最匹配工作项（含 DOI / open_access 定位）。

    对 429 限流做指数退避重试（OpenAlex 匿名搜索常限流）。
    """
    url = "https://api.openalex.org/works"
    params = {
        "search": title_or_name,
        "per-page": 5,
        "select": "title,doi,publication_year,primary_location,open_access",
    }
    for attempt in range(retries):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429:
                wait = min(2 ** attempt * 2, 15)
                time.sleep(wait)
                continue
            if r.status_code != 200:
                return None
            results = r.json().get("results", [])
            if not results:
                return None
            # 取标题相似度最高者
            best, best_sim = None, 0.0
            for item in results:
                title = item.get("title") or ""
                sim = _title_sim(title_or_name, title)
                if sim > best_sim:
                    best, best_sim = item, sim
            return best if best_sim >= 0.5 else None
        except Exception:
            return None
    return None


def _crossref_search(title_or_name: str, client: httpx.Client, retries: int = 3) -> dict | None:
    """Crossref 按标题检索，返回最匹配项（含 DOI）。对限流做退避重试。"""
    url = "https://api.crossref.org/works"
    params = {"query.title": title_or_name, "rows": 5, "select": "title,DOI,issued,container-title"}
    for attempt in range(retries):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429:
                time.sleep(min(2 ** attempt * 2, 15))
                continue
            if r.status_code != 200:
                return None
            items = r.json().get("message", {}).get("items", [])
            if not items:
                return None
            best, best_sim = None, 0.0
            for item in items:
                title = (item.get("title") or [""])[0]
                sim = _title_sim(title_or_name, title)
                if sim > best_sim:
                    best, best_sim = item, sim
            return best if best_sim >= 0.5 else None
        except Exception:
            return None
    return None


def _arxiv_search(title: str, client: httpx.Client) -> str | None:
    """arXiv API 按标题检索，返回 arXiv id（如 2105.xxxx）。"""
    try:
        r = client.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": f"ti:{quote(title)}", "max_results": 5},
        )
        if r.status_code != 200:
            return None
        ids = re.findall(r"<id>http://arxiv.org/abs/([^<]+)</id>", r.text)
        return ids[0] if ids else None
    except Exception:
        return None


def _title_sim(a: str, b: str) -> float:
    """粗标题相似度（字符级 bigram Jaccard），用于多候选排序。"""
    a = re.sub(r"[^a-z0-9 ]", "", a.lower())
    b = re.sub(r"[^a-z0-9 ]", "", b.lower())
    if not a or not b:
        return 0.0
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    return inter / max(len(sa), len(sb))


def locate_source(method: str, known_title: str = "", timeout: float = 10.0) -> TruthHit:
    """定位 baseline 的源论文：本地索引 → OpenAlex → Crossref → arXiv。

    method: baseline 方法名（如 "GedGNN"、"ReAct"）
    known_title: 若已知源论文标题（如从 bib 解析），优先用它检索更准。
    """
    hit = TruthHit(method=method, found=False)

    # 1) 本地索引
    idx = load_index()
    local = lookup_local(method, idx)
    if local and (local.get("title") or local.get("cite_key")):
        hit.found = True
        hit.source = "local_index"
        hit.title = local.get("title", "")
        hit.venue = local.get("venue", "")
        hit.year = str(local.get("year", "") or "")
        hit.note = local.get("note", "")
        return hit

    query = known_title or method
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}) as client:
        # 2) OpenAlex
        oa = _openalex_search(query, client)
        if oa:
            hit.found = True
            hit.source = "openalex"
            hit.title = oa.get("title") or ""
            hit.doi = (oa.get("doi") or "").replace("https://doi.org/", "")
            hit.year = str(oa.get("publication_year") or "")
            loc = oa.get("primary_location") or {}
            src = loc.get("source") or {}
            hit.venue = (src.get("display_name") or "") if isinstance(src, dict) else ""
            return hit

        # 3) Crossref
        cr = _crossref_search(query, client)
        if cr:
            hit.found = True
            hit.source = "crossref"
            hit.title = (cr.get("title") or [""])[0]
            hit.doi = cr.get("DOI") or ""
            hit.venue = (cr.get("container-title") or [""])[0]
            year = cr.get("issued", {}).get("date-parts", [[None]])[0][0]
            hit.year = str(year) if year else ""
            return hit

        # 4) arXiv（兜底，仅当有标题时）
        if known_title or hit.title:
            ax = _arxiv_search(known_title or query, client)
            if ax:
                hit.found = True
                hit.source = "arxiv"
                hit.arxiv_id = ax
                hit.title = known_title or hit.title
                return hit

    hit.note = "未能定位源论文（OpenAlex/Crossref/arXiv 均无匹配）"
    return hit


def extract_baselines_from_tex(tex_text: str) -> list[str]:
    """从 .tex 正文的 Baselines 段落 / 对比表里粗提取 baseline 方法名。

    启发式：找 ``\\textbf{XXX}~\\cite{key}`` 模式，或表格行首的裸方法名。
    这是「粗提取」，精确识别交给 table_forensics 的 ParsedTable。
    """
    names: list[str] = []
    # 模式1：\textbf{Name}~\cite{key}（Baselines 段落常见）
    for m in re.finditer(r"\\textbf\{([^}]+)\}~?\\cite\{[^}]+\}", tex_text):
        names.append(m.group(1).strip())
    # 模式2：表格里带 cite 的方法名（行首 名字 & 或 名字~\\cite）
    for m in re.finditer(r"^\s*([A-Za-z][A-Za-z0-9\-\*\+\. ]{1,40}?)~?\\cite\{[^}]+\}", tex_text, re.M):
        names.append(m.group(1).strip())
    # 去重（保序）
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        k = _norm(n)
        if k and k not in seen:
            seen.add(k)
            out.append(n)
    return out


def fetch_truth_for_baseline(
    method: str,
    known_title: str = "",
    out_index: Path = DEFAULT_INDEX,
    slow: bool = True,
) -> TruthHit:
    """按需定位单个 baseline 的源论文，并回填索引定位信息（不含数值真值）。

    slow=True 时在下载间 sleep，防反爬（同 OpenReview 经验）。
    """
    hit = locate_source(method, known_title=known_title)
    if hit.found and hit.title:
        # 回填索引（去重增量）
        _append_to_index(out_index, method, hit)
    return hit


def _append_to_index(index_path: Path, method: str, hit: TruthHit) -> None:
    """把新抓到的 baseline 回填进索引（去重、不覆盖已有真值）。"""
    idx = load_index(index_path)
    baselines = idx.get("baselines", [])
    existing = lookup_local(method, idx)
    if existing:
        # 已有条目：只补缺的定位字段，不覆盖 truth
        for k, v in (("title", hit.title), ("venue", hit.venue), ("year", hit.year), ("doi", hit.doi)):
            if v and not existing.get(k):
                existing[k] = v
        if hit.arxiv_id and not existing.get("arxiv_id"):
            existing["arxiv_id"] = hit.arxiv_id
    else:
        baselines.append(
            {
                "method": method,
                "domain": "",
                "source_project": "",
                "cite_key": None,
                "title": hit.title,
                "venue": hit.venue,
                "year": hit.year,
                "doi": hit.doi,
                "arxiv_id": hit.arxiv_id,
                "truth": None,
                "note": f"按需抓取回填（{hit.source}）",
            }
        )
    idx["baselines"] = baselines
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        # 写失败（只读目录 / 无权限 / 索引未配置）时静默，不回填也不中断审计
        return


# ── 对表逻辑（外部真值库的收官：学生论文 baseline 数值 vs 源论文真值） ──────

def compare_baseline_against_truth(
    method: str,
    reported_values: list[float],
    truth_values: list[float] | None,
    tolerance: float = 0.02,
) -> dict:
    """把学生论文里某 baseline 的数值与源论文真值逐格对表，返回差异摘要。

    这是 ETH「Manipulated Scores」检测的最终形态：ETH 实锤 HiKGR 的手法就是
    「相对已发表真值，83/108 格吻合、13 格只降不升」。本函数报告：
      - matches: 吻合的格数
      - lowered / raised: 相对真值只降 / 只升的格数
      - max_lower / max_raise: 最大降幅 / 升幅
      - only_lowered: 是否存在「只降不升」的可疑单向偏移（ETH 核心信号）

    truth_values 为 None（真值未知）时，返回 status="no_truth"，提示需按需抓取。
    """
    if truth_values is None or not truth_values:
        return {"status": "no_truth", "method": method, "note": "源论文真值未入库，需按需抓取"}

    if len(reported_values) != len(truth_values):
        # 长度不一致：取公共前缀对齐（列顺序通常一致）
        common = min(len(reported_values), len(truth_values))
        reported_values = reported_values[:common]
        truth_values = truth_values[:common]

    if not reported_values:
        return {"status": "empty", "method": method}

    matches = 0
    lowered = 0
    raised = 0
    max_lower = 0.0
    max_raise = 0.0
    for rv, tv in zip(reported_values, truth_values):
        diff = rv - tv
        if abs(diff) <= tolerance:
            matches += 1
        elif diff < 0:
            lowered += 1
            max_lower = max(max_lower, -diff)
        else:
            raised += 1
            max_raise = max(max_raise, diff)

    n = len(reported_values)
    # 「只降不升」且降幅系统性（≥3 格、无升）→ 高度疑似人为压 baseline
    only_lowered = lowered >= 3 and raised == 0 and lowered / n >= 0.5

    return {
        "status": "compared",
        "method": method,
        "total": n,
        "matches": matches,
        "lowered": lowered,
        "raised": raised,
        "max_lower": round(max_lower, 4),
        "max_raise": round(max_raise, 4),
        "only_lowered": only_lowered,
    }


def detect_truth_discrepancy(
    parsed_tables: list,
    index_path: Path = DEFAULT_INDEX,
) -> list:
    """对 ParsedTable 里的 baseline 数值，查本地真值索引并逐格对表。

    返回 Finding 列表（category="truth_discrepancy"）。真值未知的 baseline 只
    标注「待抓取」，不报矛盾（避免无真值时瞎报）。
    """
    from ..models import Finding, Severity

    idx = load_index(index_path)
    findings: list = []
    truth_missing: set[str] = set()

    # 从 ParsedTable 提取「方法名 -> 数值列表」
    for tb in parsed_tables:
        for row_name, row_cells in getattr(tb, "rows", []) or []:
            values: list[float] = []
            for c in row_cells or []:
                if c is None:
                    continue
                v = getattr(c, "value", None)
                if isinstance(v, (int, float)):
                    values.append(float(v))
            if not values:
                continue
            # 查本地索引：这个方法名是否命中已知 baseline
            local = lookup_local(row_name, idx)
            if local is None:
                continue
            truth = local.get("truth")
            if not truth:
                truth_missing.add(row_name)
                continue
            cmp = compare_baseline_against_truth(row_name, values, truth)
            if cmp.get("only_lowered"):
                findings.append(
                    Finding(
                        category="truth_discrepancy",
                        severity=Severity.HIGH,
                        title=f"baseline `{row_name}` 相对已发表真值「只降不升」（疑似人为压基线）",
                        location=f"{tb.file_rel}:{tb.line_no}",
                        evidence=(
                            f"{cmp['total']} 格中 {cmp['matches']} 格吻合、"
                            f"{cmp['lowered']} 格偏低、{cmp['raised']} 格偏高，"
                            f"最大降幅 {cmp['max_lower']}，无任何升高——"
                            f"与 ETH 实锤的 HiKGR「13 格只降不升」手法一致。"
                        ),
                        suggestion="核对源论文真值（见本机真值索引），确认是否被逐格下调以制造优势。",
                        extra={"method": row_name, "cmp": cmp},
                    )
                )

    if truth_missing:
        findings.append(
            Finding(
                category="truth_discrepancy",
                severity=Severity.INFO,
                title=f"{len(truth_missing)} 个 baseline 命中索引但真值未录入，跳过对表",
                location="truth_fetcher",
                evidence=(
                    f"以下 baseline 在本地真值索引中有定位、但 truth 为 null，"
                    f"无法逐格对表：{', '.join(sorted(truth_missing))}。"
                    f"真值需人工录入索引（本工具不回填数值真值）。"
                ),
                suggestion="如需做「压基线」检测，请人工录入这些 baseline 的源论文真值后重跑。",
                extra={"baselines": sorted(truth_missing)},
            )
        )
    return findings
