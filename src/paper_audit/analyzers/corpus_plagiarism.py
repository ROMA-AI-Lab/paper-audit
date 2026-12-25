"""跨论文洗稿 / 兄弟投稿检测（corpus-level plagiarism / sibling-submission forensics）。

补齐 ``analyze_corpus_pdfs`` 的两个盲区——它只查「矢量曲线指纹 + 位图 dHash」，
但 ETH 实锤的 Duplicated Submissions 里有相当一部分造假的信号不在图里，而在：

1. **跨论文表格雷同**：两张表的「行标签 + 数值」逐字相同（整表复制 / baseline rows 逐字复制）。
   例：ETH 实锤的 ``#8383 TIM`` 与 ``#1861 IAFM`` 共享完全一致的 Table 1；
   ``#48191`` 与 ``#44934`` 的 10 个 graph benchmark baseline rows 完全相同。
2. **跨论文正文文本雷同**：两篇论文共享大量逐字（verbatim）正文片段。
   例：``#48191`` 与 ``#44934`` 共享 22%/29% 正文（64 段 >=10 词 verbatim）；
   四篇多语种安全论文共享同一段 145 词 Ethics Statement。

设计原则：只报「行标签 + 数值逐字相同」和「长 n-gram 逐字相同」这类铁证级信号，
不做模糊相似度（避免把共享参考文献 / 常见句式误报成洗稿）。
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

try:  # PyMuPDF >= 1.24 推荐入口
    import pymupdf as fitz
except ImportError:  # pragma: no cover - 老版本兼容
    import fitz

from ..config import ProjectConfig
from ..models import Finding, Severity
from .pdf_table_forensics import _build_table, _page_captions
from .table_forensics import ParsedTable

# —— 阈值（可经 ProjectConfig.threshold 覆盖，默认取这里的保守值） ——
_MIN_SHARED_TABLE_ROWS = 3        # 两篇论文至少共享 3 行「标签+数值逐字相同」才报
_MIN_SHARED_TEXT_RATIO = 0.03     # 两篇论文共享「罕见正文 n-gram」占较短论文正文的比例下限（3%）
_TEXT_NGRAM = 12                  # 逐字文本片段长度（词数）

# 英文停用词（过滤「纯停用词」的 n-gram，避免常见句式假阳性）
_STOPWORDS = frozenset(
    """
    a an the and or but if then else for while of in on at to from by with as is are was
    were be been being this that these those it its they them their he she his her we our
    you your i my me not no nor so such than too very can will would should could may might
    must shall do does did have has had having also only just even more most much many few
    some any all each every both other another own same different new old high low large
    small first second last long short great little between among during before after above
    below up down out off over under again further once here there when where why how what
    which who whom whose because since although though while until unless through about
    into within without across along around against per via vs etc et al fig figure table
    section appendix we
    """.split()
)

_WORD = re.compile(r"[a-zA-Z0-9]+")

# 参考文献标题（独立行，大小写不敏感）；命中后截断正文，避免「共享参考文献」误报成洗稿
_REF_HEADER = re.compile(r"(?im)^\s*references?\s*$")

# 页眉/页脚模板（ICLR 投稿等每页重复的公共文本），逐行剔除
_BOILERPLATE_MARKERS = (
    "under review as a conference paper at iclr",
    "under review as a conference paper",
)

# 会议官方「AI 使用 / 审稿政策 / 责任声明」模板段落的关键短语（非原创内容，投稿必需）。
# 任何两篇同会投稿都会共享这些模板，必须剥离，否则会把「都遵守同一投稿模板」误报成洗稿。
_TEMPLATE_MARKERS = (
    "ai assisted or not",
    "ai policy",
    "reviewer guidelines",
    "disciplinary action",
    "take complete responsibility",
    "llm generated falsehoods",
    "hallucinations or misrepresentations",
    "accuracy integrity and claims",
    "required disclosure tasks",
    "data collection or deployment decisions",
    "we use existing research",
)


def _strip_page_boilerplate(text: str) -> str:
    """去掉每页重复的公共文本：续行号（纯数字行）+ 页眉模板行 + 官方模板段落。"""
    kept: list[str] = []
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            continue
        if s.isdigit():
            continue
        low = s.lower()
        if any(marker in low for marker in _BOILERPLATE_MARKERS):
            continue
        if any(marker in low for marker in _TEMPLATE_MARKERS):
            continue
        kept.append(s)
    return "\n".join(kept)


def _tables_of_pdf(pdf_path: Path, rel: str) -> list[ParsedTable]:
    """提取单个 PDF 的所有结果表（复用 pdf_table_forensics 的解析，只取数值表）。"""
    tables: list[ParsedTable] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return tables
    with doc:
        for page_no, page in enumerate(doc, start=1):
            try:
                found = page.find_tables()
            except Exception:
                continue
            captions = _page_captions(page)
            for idx, tab in enumerate(found.tables, start=1):
                try:
                    raw_rows = tab.extract()
                except Exception:
                    continue
                caption = captions[min(idx - 1, len(captions) - 1)] if captions else f"Table @{page_no}"
                tb = _build_table(raw_rows, rel, page_no, caption, idx)
                if tb is not None:
                    tables.append(tb)
    return tables


def _table_row_sigs(tb: ParsedTable) -> set[tuple[str, tuple[float, ...]]]:
    """表格的「行签名」集合：每一行 = (归一化行标签, 数值 tuple 量化到 3 位小数)。"""
    sigs: set[tuple[str, tuple[float, ...]]] = set()
    for label, nums in tb.rows:
        vals = tuple(round(n.value, 3) for n in nums if n is not None)
        if len(vals) < 2:
            continue
        sigs.add((label.strip().lower(), vals))
    return sigs


def _body_text(pdf_path: Path, max_pages: int = 40) -> str:
    """提取 PDF 正文文本：剥离页眉/续行号，并在「参考文献」标题处截断。

    这是 Turnitin 等查重系统的「排除参考文献（exclude bibliography）」同款做法——
    两篇同领域论文共享参考文献列表是正常现象，绝不能当成洗稿信号。
    """
    parts: list[str] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return ""
    with doc:
        for page in doc[:max_pages]:
            try:
                text = _strip_page_boilerplate(page.get_text() or "")
            except Exception:
                continue
            m = _REF_HEADER.search(text)
            if m:
                parts.append(text[: m.start()])
                break
            parts.append(text)
    return "\n".join(parts)


def _words(text: str) -> list[str]:
    """分词并去掉纯数字 token（表格/公式里的数字行号会造成跨论文假阳性）。"""
    return [w for w in _WORD.findall(text.lower()) if not w.isdigit()]


def _text_ngrams(text: str, n: int = _TEXT_NGRAM) -> set[tuple[str, ...]]:
    """正文的 n-gram 集合（逐字片段），过滤纯停用词片段（数字已在 _words 去掉）。"""
    words = _words(text)
    if len(words) < n:
        return set()
    grams: set[tuple[str, ...]] = set()
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        content = [w for w in gram if w not in _STOPWORDS]
        if len(content) < 2:
            continue
        grams.add(gram)
    return grams


def analyze_corpus_tables(pdf_dir: Path, cfg: ProjectConfig | None = None) -> list[Finding]:
    """跨论文表格雷同：检出两篇论文共享「行标签 + 数值逐字相同」的结果表行。"""
    cfg = cfg or ProjectConfig()
    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )
    papers: list[tuple[str, list[ParsedTable]]] = []
    for pdf in pdfs:
        rel = str(pdf.relative_to(pdf_dir))
        tables = _tables_of_pdf(pdf, rel)
        if tables:
            papers.append((rel, tables))

    if len(papers) < 2:
        return []

    min_rows = cfg.threshold("corpus_table_shared_rows") or _MIN_SHARED_TABLE_ROWS
    findings: list[Finding] = []
    for i in range(len(papers)):
        rel_a, tables_a = papers[i]
        sigs_a = {sig for tb in tables_a for sig in _table_row_sigs(tb)}
        if not sigs_a:
            continue
        for j in range(i + 1, len(papers)):
            rel_b, tables_b = papers[j]
            sigs_b = {sig for tb in tables_b for sig in _table_row_sigs(tb)}
            shared = sigs_a & sigs_b
            if len(shared) < min_rows:
                continue
            sample = "；".join(f"{lab}=({', '.join(f'{v:g}' for v in vals)})" for lab, vals in sorted(shared)[:4])
            findings.append(
                Finding(
                    category="corpus_table_duplicate",
                    severity=Severity.HIGH,
                    title=f"跨论文结果表逐字雷同：{rel_a} <-> {rel_b}",
                    location=f"{rel_a} <-> {rel_b}",
                    evidence=(
                        f"两篇论文共享 {len(shared)} 行「行标签 + 数值逐字相同」的结果表行"
                        f"（阈值 >= {min_rows}）。示例: {sample}"
                    ),
                    suggestion="人工核对两篇论文对应表格，判断是否为未经引用的整表/基线行复制（兄弟投稿或洗稿）。",
                    extra={"shared_rows": len(shared), "sample": sample},
                )
            )
    return findings


def analyze_corpus_text(pdf_dir: Path, cfg: ProjectConfig | None = None) -> list[Finding]:
    """跨论文正文文本雷同：检出两篇论文共享大量逐字（verbatim）且语料库内罕见的正文片段。

    用 IDF 加权剔除「公共模板文本」（AI-use 声明、通用句式、共享参考文献等在所有
    论文里都出现的 n-gram），只保留「少数论文独有」的罕见片段——这正是 ETH 判据里
    「~90% new to this pair」的含义，避免把模板文本误报成洗稿。
    """
    cfg = cfg or ProjectConfig()
    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )
    papers: list[tuple[str, set[tuple[str, ...]]]] = []
    for pdf in pdfs:
        rel = str(pdf.relative_to(pdf_dir))
        grams = _text_ngrams(_body_text(pdf))
        if grams:
            papers.append((rel, grams))

    if len(papers) < 2:
        return []

    # 文档频率（df）：一个 n-gram 在多少篇论文里出现
    df: dict[tuple[str, ...], int] = defaultdict(int)
    for _, grams in papers:
        for g in grams:
            df[g] += 1

    # 只保留罕见 n-gram（df <= max_df），公共模板（df 高）自动降噪
    max_df = int(cfg.threshold("corpus_text_max_df") or 4)
    rare = {g for g, c in df.items() if c <= max_df}

    # 判据：共享「罕见 n-gram」占较短论文正文 n-gram 总数的比例（对齐 ETH 博客「共享 22%/29% 正文」的
    # 百分比口径），而非单纯数共享段数——后者无法区分「整篇复制」与「共享一小段官方模板」。
    min_ratio = cfg.threshold("corpus_text_min_ratio") or _MIN_SHARED_TEXT_RATIO
    findings: list[Finding] = []
    for i in range(len(papers)):
        rel_a, grams_a = papers[i]
        rare_a = grams_a & rare
        if not rare_a:
            continue
        for j in range(i + 1, len(papers)):
            rel_b, grams_b = papers[j]
            shared = rare_a & grams_b
            if not shared:
                continue
            ratio = len(shared) / max(min(len(grams_a), len(grams_b)), 1)
            if ratio < min_ratio:
                continue
            sample = " ".join(sorted(shared, key=len, reverse=True)[0])
            findings.append(
                Finding(
                    category="corpus_text_duplicate",
                    severity=Severity.HIGH,
                    title=f"跨论文正文逐字雷同：{rel_a} <-> {rel_b}",
                    location=f"{rel_a} <-> {rel_b}",
                    evidence=(
                        f"两篇论文共享 {len(shared)} 段 {_TEXT_NGRAM} 词逐字正文片段，"
                        f"约占较短论文正文的 {ratio*100:.1f}%（阈值 >= {min_ratio*100:.0f}%），"
                        f"且均为语料库内罕见片段（文档频率 <= {max_df}）。"
                        f"最长示例: \"{sample[:160]}\""
                    ),
                    suggestion="人工核对两篇论文正文，判断是否为未经引用的正文洗稿 / 兄弟投稿。",
                    extra={"shared_grams": len(shared), "shared_ratio": round(ratio, 4), "sample": sample[:160]},
                )
            )
    return findings


_MIN_SHARED_VALUE_SIGS = 5  # 两篇论文共享「带标准差实验数值」的下限（此类数值随机撞车概率极低）


def _table_value_sigs(tb: ParsedTable) -> set[tuple[float, float]]:
    """表格里「带标准差实验数值」的量化签名 (value, std)。

    只取带 ``±std`` 的数值——它们是论文自己跑出来的具体实验结果，而非公开 benchmark
    基线值，因此随机两篇论文几乎不会偶然共享，是「数值复用洗稿」的高精度信号。
    """
    sigs: set[tuple[float, float]] = set()
    for _label, nums in tb.rows:
        for n in nums:
            if n is None or n.std is None:
                continue
            sigs.add((round(n.value, 3), round(n.std, 3)))
    return sigs


def _llm_value_reuse(llm_caller, rel_a: str, rel_b: str, shared: set[tuple[float, float]]) -> bool | None:
    """调用可插拔 LLM 判断「两组带 std 数值是否来自同一批实验的复用」。

    返回 True=确认复用，False=判定无关，None=LLM 不可用/超时（降级为 INFO 候选）。
    """
    sample = "、".join(f"{v}±{s}" for v, s in sorted(shared)[:12])
    prompt = (
        "你是学术诚信审查助手。下面两组「数值±标准差」分别来自两篇不同论文的实验结果表。\n"
        f"论文 A: {rel_a}\n论文 B: {rel_b}\n"
        f"两篇论文共享的带标准差实验数值（value ± std）: {sample}\n\n"
        "请判断：这些数值是否很可能来自同一批实验的复用（即其中一篇复制了另一篇的实验结果，"
        "只是重新排列了表格的行列结构、改了行标签/列名）？注意：若这些数值是领域内公开 benchmark "
        "的公认基线值，则不应判为复用。\n"
        '只输出一行 JSON：{"reuse": true 或 false, "confidence": "high|medium|low", "reason": "一句话理由"}'
    )
    try:
        out = llm_caller(prompt)
        m = re.search(r'"reuse"\s*:\s*(true|false)', out, re.IGNORECASE)
        if not m:
            return None
        return m.group(1).lower() == "true"
    except Exception:
        return None


def analyze_corpus_table_value_reuse(
    pdf_dir: Path, cfg: ProjectConfig | None = None, llm_caller=None
) -> list[Finding]:
    """跨论文「数值复用」检测：两篇论文共享大量带标准差实验数值，但行标签/列名被重组。

    这是比「整行逐字复制」更隐蔽的洗稿手法（ETH 实锤的 QRAFT↔RAMP 即此：把三列 RMSE/PRD/SNR
    压成一列 MAE、行标签改成 "Fixed Precision"）。verbatim 整行签名抓不到，需靠「带 std 数值
    多重集合重叠」粗筛，再交 LLM/人工确证，故默认输出 INFO（候选）级别。
    """
    cfg = cfg or ProjectConfig()
    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )
    papers: list[tuple[str, set[tuple[float, float]]]] = []
    for pdf in pdfs:
        rel = str(pdf.relative_to(pdf_dir))
        sigs: set[tuple[float, float]] = set()
        for tb in _tables_of_pdf(pdf, rel):
            sigs |= _table_value_sigs(tb)
        if sigs:
            papers.append((rel, sigs))

    if len(papers) < 2:
        return []

    min_overlap = int(cfg.threshold("corpus_table_value_overlap") or _MIN_SHARED_VALUE_SIGS)
    findings: list[Finding] = []
    for i in range(len(papers)):
        rel_a, sigs_a = papers[i]
        for j in range(i + 1, len(papers)):
            rel_b, sigs_b = papers[j]
            shared = sigs_a & sigs_b
            if len(shared) < min_overlap:
                continue
            sample = "、".join(f"{v}±{s}" for v, s in sorted(shared)[:8])
            verdict = _llm_value_reuse(llm_caller, rel_a, rel_b, shared) if llm_caller else None
            if verdict is True:
                sev, note = Severity.MEDIUM, "（LLM 判定为同批实验复用）"
            elif verdict is False:
                continue  # LLM 判定无关，不报
            else:
                sev, note = Severity.INFO, "（候选：建议人工/LLM 复核）"
            findings.append(
                Finding(
                    category="corpus_table_value_reuse",
                    severity=sev,
                    title=f"跨论文数值复用疑似：{rel_a} <-> {rel_b}",
                    location=f"{rel_a} <-> {rel_b}",
                    evidence=(
                        f"两篇论文共享 {len(shared)} 个「数值±标准差」实验值（阈值 >= {min_overlap}）"
                        f"{note}。示例: {sample}"
                    ),
                    suggestion=(
                        "核对两篇论文对应表格，判断是否为同一批实验结果的复用（行标签/列名被重组掩盖）。"
                    ),
                    extra={"shared_values": len(shared), "sample": sample},
                )
            )
    return findings


def analyze_corpus_plagiarism(pdf_dir: Path, cfg: ProjectConfig | None = None, llm_caller=None) -> list[Finding]:
    """跨论文洗稿检测总入口：表格雷同 + 正文文本雷同 + 数值复用（LLM 增强）。

    ``llm_caller`` 为可插拔 LLM 判断器（见 ``text_figure_consistency.build_llm_caller``），
    仅用于「数值复用」这类无法靠 verbatim 硬证据定性的候选，不影响 verbatim 铁证级输出。
    """
    findings: list[Finding] = []
    findings.extend(analyze_corpus_tables(pdf_dir, cfg=cfg))
    findings.extend(analyze_corpus_text(pdf_dir, cfg=cfg))
    findings.extend(analyze_corpus_table_value_reuse(pdf_dir, cfg=cfg, llm_caller=llm_caller))
    return findings
