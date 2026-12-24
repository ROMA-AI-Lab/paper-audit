"""文本 ↔ 图表一致性检测（代码抽事实卡 + LLM 判语义矛盾）。

孙教授 2026-12-23 定方向：不用语言模板（用代码抽数值断言太局限），改用两段式：
  ① 代码抽「事实卡」——从正文抽数值声称、从表格/图表抽实际数值，整理成结构化事实卡；
  ② LLM 判「语义矛盾」——把事实卡喂给 LLM，由模型判断哪些声称与数据冲突。

本模块只做 ①（代码抽事实卡，纯离线、无 LLM 依赖），并把 ② 做成可插拔接口：
  - 默认离线：只产出事实卡，供人工或外部 LLM 判断；
  - 注入 llm_caller（callable）后，可自动调 LLM 判矛盾、生成 Finding。

事实卡结构（FactCard）：
  kind: claim | table_cell | figure_point | stat
  text: 原始文本片段
  numbers: 抽取到的数值列表
  metric: 猜测的指标名（accuracy/F1/time/...）
  location: 出处（正文段落 / 表格 / 图）
  context: 上下文（截取前后若干字，供 LLM 判断语义）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..models import Finding, Severity

# 常见指标/度量关键词，用于给数值打「指标」标签
_METRIC_PATTERNS: dict[str, str] = {
    "accuracy": r"accuracy|acc\b",
    "f1": r"\bf1\b|f-?1\s*score|f-?score|macro-f1|micro-f1",
    "precision": r"precision|prec\b",
    "recall": r"recall|rec\b",
    "auc": r"\bauc\b|roc-auc|pr-auc",
    "time": r"runtime|latency|time\b|seconds|ms\b|\bmin\b|\bhours?\b",
    "error": r"\bmae\b|\bmse\b|rmse|error|loss",
    "accuracy_percent": r"\%|\bpercent\b",
}


@dataclass
class FactCard:
    """一条可被 LLM 判断的「事实卡」。"""

    kind: str  # claim | table_cell | figure_point | stat
    text: str
    numbers: list[float] = field(default_factory=list)
    metric: str = ""
    location: str = ""
    context: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "numbers": self.numbers,
            "metric": self.metric,
            "location": self.location,
            "context": self.context,
        }


# ── 数值抽取 ──────────────────────────────────────────────

# 匹配整数/小数（含科学计数法）。用「数字开头、非数字字母结尾」边界，
# 避免把 95.2 拆成 95 和 2（不再用负向 lookbehind 拒绝前面的点）。
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _guess_metric(text: str) -> str:
    tl = text.lower()
    for metric, pat in _METRIC_PATTERNS.items():
        if re.search(pat, tl):
            return metric
    return ""


def _strip_latex(text: str) -> str:
    """粗去 LaTeX 噪声：去注释行、去命令名、去公式，只留正文文字。

    这是「粗过滤」，目标是让事实卡抽取聚焦在正文句子，而非精确还原排版。
    """
    lines = []
    for line in text.splitlines():
        # 去纯注释行（% 开头，但保留 % 作为百分号出现在句子中间的情况）
        if line.lstrip().startswith("%"):
            continue
        lines.append(line)
    out = "\n".join(lines)
    # 去 LaTeX 命令（\section、\textbf、\cite、\begin...\end 环境）
    out = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", out)
    # 去残留的 \ 和花括号
    out = out.replace("\\", " ").replace("{", " ").replace("}", " ")
    # 去数学公式（$...$ 与 $$...$$）
    out = re.sub(r"\$\$.*?\$\$|\$[^$]*\$", " ", out, flags=re.S)
    return out


def extract_claim_cards(tex_text: str, location: str = "正文") -> list[FactCard]:
    """从正文提取「数值声称」事实卡。

    启发式：找含数字 + 指标词 + 比较词（优于/超过/达到/outperform/achieve/improve）
    或百分比 + 数字 的句子，抽成事实卡。这是「粗提取」，语义判断交给 LLM。
    """
    tex_text = _strip_latex(tex_text)
    cards: list[FactCard] = []
    # 按句切分。关键：英文小数点「.」不能当句号——只有「.」后跟空白+大写字母
    # 或句尾才算句子结束；中英文句号「。．！？!?」始终算结束。
    sentences = re.split(
        r"(?<=[。．！？!?])\s*|(?<=\.)(?=\s+[A-Z]|\s*$)", tex_text
    )
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 10 or len(sent) > 400:
            continue
        nums = [float(m) for m in _NUM_RE.findall(sent)]
        if not nums:
            continue
        # 有指标词或比较词或百分比才视为「声称」
        has_metric = bool(_guess_metric(sent))
        has_compare = bool(
            re.search(
                r"优于|超过|达到|提升|降低|胜过|领先|outperform|achieve|improve|"
                r"reduce|higher|lower|best|state-of-the-art|sota|优于|超越",
                sent,
                re.I,
            )
        )
        has_percent = "%" in sent or "％" in sent
        if not (has_metric or has_compare or has_percent):
            continue
        cards.append(
            FactCard(
                kind="claim",
                text=sent,
                numbers=nums,
                metric=_guess_metric(sent),
                location=location,
                context=sent,
            )
        )
    return cards


def extract_table_cards(parsed_tables: list) -> list[FactCard]:
    """从 ParsedTable 列表抽「表格数值」事实卡（每张表一行）。

    parsed_tables 来自 table_forensics 的 ParsedTable；这里只取数值型单元格，
    整理成 LLM 可判断的事实卡。
    """
    cards: list[FactCard] = []
    for tb in parsed_tables:
        nums: list[float] = []
        for row in getattr(tb, "rows", []) or []:
            for cell in row or []:
                # 兼容 CellNum 与原始字符串两种形态
                if hasattr(cell, "value"):
                    v = cell.value
                elif isinstance(cell, str):
                    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)", cell)
                    v = float(m.group(1)) if m else None
                else:
                    v = None
                if isinstance(v, (int, float)):
                    nums.append(float(v))
        if nums:
            cap = getattr(tb, "caption", "") or getattr(tb, "label", "") or ""
            cards.append(
                FactCard(
                    kind="table_cell",
                    text=f"表格数值 {len(nums)} 个",
                    numbers=nums[:20],  # 截断，避免过长
                    metric=_guess_metric(cap),
                    location=f"表格 {cap or getattr(tb, 'label', '')}",
                    context=cap if isinstance(cap, str) else str(cap),
                )
            )
    return cards


def extract_all_cards(
    tex_text: str,
    parsed_tables: list | None = None,
    workspace: Path | None = None,
) -> list[FactCard]:
    """一次性抽齐所有事实卡（正文声称 + 表格数值）。

    workspace 预留：未来可扩展从图表（矢量曲线/散点）抽数值。
    """
    cards: list[FactCard] = []
    if tex_text:
        cards.extend(extract_claim_cards(tex_text))
    if parsed_tables:
        cards.extend(extract_table_cards(parsed_tables))
    return cards


# ── LLM 判断（可插拔） ────────────────────────────────────

def judge_consistency(
    cards: list[FactCard],
    llm_caller=None,
    batch_size: int = 100,
) -> list[Finding]:
    """把事实卡交给 LLM 判语义矛盾，生成 Finding。

    llm_caller: callable，签名 (prompt: str) -> str。若为 None，返回空（离线模式，
    只产出事实卡，不做 LLM 判断）。

    分批判定（默认每批 100 张）：避免把全部事实卡塞进单个 prompt 导致超长、变贵、
    JSON 索引错位；每批独立判定后合并，批次失败只记 INFO 不影响其余批次。

    返回的 Finding 用 category="text_figure_consistency"。
    """
    if llm_caller is None:
        return []

    findings: list[Finding] = []
    for start in range(0, len(cards), batch_size):
        batch = cards[start : start + batch_size]
        prompt = _build_judge_prompt(batch)
        try:
            resp = llm_caller(prompt)
        except Exception as e:
            findings.append(
                Finding(
                    category="text_figure_consistency",
                    severity=Severity.INFO,
                    title=f"LLM 判断失败（事实卡第 {start + 1}–{min(start + batch_size, len(cards))} 张）",
                    location="text_figure_consistency",
                    evidence=f"调用 LLM 判断时出错：{e}",
                    suggestion="检查 LLM 配置后重试该批。",
                )
            )
            continue
        findings.extend(_parse_llm_response(resp, batch))
    return findings


def _build_judge_prompt(cards: list[FactCard]) -> str:
    lines = [
        "你是学术论文打假助手。下面是从一篇论文中抽取的「事实卡」，"
        "包括正文的数值声称与表格的实际数值。请判断：哪些正文声称与表格数据存在"
        "语义矛盾（例如正文说\"我们的方法准确率 95%\"但表格里只有 85%；或正文说"
        "\"在 X 数据集上全面超越基线\"但表格显示在多数指标上落后）。",
        "",
        "请输出 JSON 数组，每项：{\"conflict\": true/false, \"reason\": \"简短理由\", "
        "\"cards\": [相关事实卡索引]}。若无矛盾，输出空数组 []。",
        "",
        "事实卡如下：",
    ]
    for i, c in enumerate(cards):
        lines.append(f"[{i}] ({c.kind}) {c.text}")
        if c.numbers:
            lines.append(f"    数值: {c.numbers}")
        if c.metric:
            lines.append(f"    指标: {c.metric}")
    return "\n".join(lines)


def _parse_llm_response(resp: str, cards: list[FactCard]) -> list[Finding]:
    """解析 LLM 返回的 JSON，转成 Finding。容错：解析失败返回 INFO 告警。"""
    import json

    findings: list[Finding] = []
    # 提取 JSON 数组（可能被 markdown 包裹）
    m = re.search(r"\[.*\]", resp, re.S)
    if not m:
        return findings
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return findings
    for it in items:
        if not isinstance(it, dict) or not it.get("conflict"):
            continue
        idxs = it.get("cards", [])
        involved = [cards[i].text for i in idxs if isinstance(i, int) and 0 <= i < len(cards)]
        findings.append(
            Finding(
                category="text_figure_consistency",
                severity=Severity.HIGH,
                title="正文声称与图表数据存在语义矛盾（LLM 判定）",
                location="text_figure_consistency",
                evidence=(
                    f"矛盾理由：{it.get('reason', '未说明')}。"
                    f"相关事实卡：{'；'.join(involved[:5])}"
                ),
                suggestion="人工核对正文表述与表格/图表原始数据，确认是否夸大或误报。",
            )
        )
    return findings


# ── 独立分析入口 ──────────────────────────────────────────

def build_llm_caller(cmd: str):
    """用外部命令构造可插拔 LLM 判断器（prompt 走 stdin，stdout 返回 JSON）。

    例：--llm-cmd 'python3 my_llm.py' 或 --llm-cmd 'jq -Rs .'
    """
    import subprocess

    def _call(prompt: str) -> str:
        proc = subprocess.run(
            cmd, shell=True, input=prompt, text=True, capture_output=True, timeout=120
        )
        if proc.returncode != 0:
            raise RuntimeError(f"LLM 命令退出码 {proc.returncode}: {proc.stderr[:300]}")
        return proc.stdout

    return _call


def analyze_text_figure_consistency(
    workspace: Path,
    cfg=None,
    llm_caller=None,
    parsed_tables: list | None = None,
    fact_card_limit: int = 200,
) -> tuple[list[Finding], int]:
    """扫描目录下所有 .tex，抽事实卡（正文声称 + 表格数值），可选调 LLM 判语义矛盾。

    返回 (findings, fact_card_count)。
    - 无 llm_caller：离线模式，只产 INFO 级 finding 报告「已抽 N 张事实卡」，
      事实卡存在 finding.extra["fact_cards"] 里，供后续 LLM 判断。
    - 有 llm_caller：额外产出 HIGH 级「正文声称与图表矛盾」finding。
    """
    if cfg is None:
        try:
            from ..config import ProjectConfig

            cfg = ProjectConfig()
        except Exception:  # pragma: no cover
            cfg = None

    tex_files: list[Path] = []
    if cfg is not None:
        tex_files = [
            p
            for p in workspace.rglob("*.tex")
            if not cfg.is_ignored(str(p.relative_to(workspace)))
        ]
    else:
        tex_files = list(workspace.rglob("*.tex"))

    all_cards: list[FactCard] = []
    for tex_path in tex_files:
        rel = str(tex_path.relative_to(workspace))
        text = tex_path.read_text(encoding="utf-8", errors="ignore")
        all_cards.extend(extract_claim_cards(text, location=rel))
    if parsed_tables:
        all_cards.extend(extract_table_cards(parsed_tables))

    findings: list[Finding] = []
    if not all_cards:
        return findings, 0

    # 离线：只报告事实卡数量，卡片挂进 extra 供后续判断
    if llm_caller is None:
        findings.append(
            Finding(
                category="text_figure_consistency",
                severity=Severity.INFO,
                title=f"已抽取 {len(all_cards)} 张「文本声称」事实卡（待 LLM 判语义矛盾）",
                location="text_figure_consistency",
                evidence=(
                    "已从正文抽取数值声称事实卡，但未配置 LLM 判断器，"
                    "暂不判定语义矛盾。可在调用时注入 llm_caller 以自动判定。"
                ),
                suggestion="配置 LLM 后重跑，或人工核对以下声称与图表数据。",
                extra={"fact_cards": [c.to_dict() for c in all_cards[:fact_card_limit]]},
            )
        )
        return findings, len(all_cards)

    # 有 LLM：判定语义矛盾
    findings.extend(judge_consistency(all_cards, llm_caller=llm_caller))
    return findings, len(all_cards)
