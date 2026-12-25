# 📋 paper-audit 常见场景提示词（复制即用）

> 大家现在都在用 Agent。与其记一堆命令行参数，不如直接把下面这些**提示词**粘给你的 Agent
> （Claude Code / Cursor / WorkBuddy / 任意 Agent），它就会自动装好 paper-audit 并完成任务。
> 每个场景都给了**中文版**和 **English 版**，按需取用。

---

## 场景 1 · 单篇论文投稿前数据真实性自检（最常用）

**适合**：投稿前 / 审稿前，对一篇论文做系统性体检，看曲线、表格、分数、引文有没有造假痕迹。

**中文提示词**：

```text
请用 paper-audit 对这篇论文做投稿前数据真实性自检：

输入：<论文 PDF 路径 / OpenReview 链接 / arXiv 链接>
（若有 LaTeX 源码目录、GitHub 代码仓库，一并给出，能查得更深）

要求：
1. 跑 `paper-audit check`，把 --json 结果也保存下来；
2. 逐条给我解读高危（HIGH）告警：这条告警的取证依据是什么、可信度多高、需要作者澄清什么；
3. 单独列出「覆盖度」章节——如果引擎提取到 0 条曲线或 0 张表，要明确说「哪些检查没做成」，
   不要默认「没查到=没问题」；
4. 位图表格、p 值、正文与图表矛盾这些点，提醒我做人工视觉复核；
5. 最后给我一份「投稿前待澄清清单」，按风险从高到低排序。

重要边界：paper-audit 是疑点生成器，不是造假鉴定器；HIGH=需作者书面澄清，0 告警≠干净。
```

**English**:

```text
Run a pre-submission data-integrity audit on this paper with paper-audit.

Input: <PDF path / OpenReview link / arXiv URL>
(If you also have the LaTeX source dir or GitHub repo, include them for a deeper check.)

Please:
1. Run `paper-audit check` and save the --json output too.
2. Explain each HIGH finding: its forensic basis, how credible it is, and what the author must clarify.
3. Report the coverage section explicitly — if the engine extracted 0 curves or 0 tables, say which checks did NOT run; never treat "no finding" as "clean".
4. Flag bitmap tables, p-values, and text-vs-figure contradictions for manual visual review.
5. Give me a pre-submission "clarification list" ordered by risk.

Boundary: paper-audit is a suspicion generator, not a fraud verdict. HIGH = needs author clarification; 0 alerts ≠ clean.
```

---

## 场景 2 · 跨论文洗稿 / 兄弟投稿检测（核心卖点）

**适合**：审稿人 / 会议程序委员 / 期刊编辑，手里有一批投稿 PDF，想找出「互相复制 / 双投 / 兄弟投稿」。

paper-audit 的跨论文检测现在覆盖**四个维度**，全部是 verbatim 硬证据、零 API 依赖：

| 维度 | 抓什么 | 判据 |
|---|---|---|
| 曲线复刻 | 跨论文曲线复制 / 仿射缩放抄袭 | 去趋势残差相关 `r ≥ 0.97` |
| 位图复制 | 纯位图论文之间的整图复制 | 位图 dHash + 逐像素差分 |
| 结果表雷同 | 整行「标签+数值」逐字复制 | 共享行数 ≥ 3 |
| 正文逐字雷同 | 整篇正文 verbatim 复制 | 共享正文比例 ≥ 3% |

**中文提示词**：

```text
我有一批投稿 PDF，请用 paper-audit 做跨论文洗稿 / 兄弟投稿检测：

输入：<包含多篇 PDF 的目录路径>

要求：
1. 跑 `paper-audit corpus-scan <目录> --out corpus_report.md`；
2. 把报告里的每对「疑似雷同论文」整理成清单，逐对说明：是哪一维命中（曲线/位图/表格/正文）、
   共享了多少内容、证据有多硬；
3. 对每对给出判断建议：是「整篇双投/兄弟投稿」还是「共享公开 baseline 的正常重叠」；
4. 提醒我：数值复用 + 改写洗稿这两类更隐蔽的手法，verbatim 检测抓不全，需要场景 3 的 LLM 复核。
```

**English**:

```text
I have a batch of submission PDFs. Run paper-audit's cross-paper plagiarism / sibling-submission detection.

Input: <directory containing multiple PDFs>

Please:
1. Run `paper-audit corpus-scan <dir> --out corpus_report.md`.
2. Turn every flagged paper pair into a list: which dimension hit (curve / bitmap / table / text), how much was shared, and how hard the evidence is.
3. For each pair, judge whether it looks like full duplication / sibling submission, or just normal overlap of public baselines.
4. Note that value-reuse and paraphrase plagiarism are subtler and need the LLM review in Scenario 3.
```

---

## 场景 3 · 数值复用 / 改写洗稿的 LLM 复核（verbatim 之外）

**适合**：场景 2 报告里标了「数值复用 / 改写洗稿需复核」的论文对，用大模型做语义增强判断。

verbatim 硬证据抓不到「把三列压成一列、行标签改成 Fixed Precision」这种**数值复用重组**，也抓不到
「换一种说法重写同一内容」的**改写洗稿**。这两类交给可插拔的 LLM（prompt 走 stdin、JSON 走 stdout）。

**中文提示词**：

```text
我要复核一批「疑似洗稿但 verbatim 检测抓不到」的论文对，请接入 LLM 语义增强：

1. 配置 LLM：复制 examples/my_llm.py，设好 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（任意 OpenAI 兼容服务）；
2. 跑 `paper-audit corpus-scan <目录> --llm-cmd 'python3 examples/my_llm.py' --out corpus_report.md`；
3. 数值复用候选会由 LLM 判断「是否同一批实验数值被重组」，确认的升级为 MEDIUM、无关的直接排除；
4. 对报告里仍标 INFO 的「数值复用候选」，逐对把两篇论文的对应表格摆出来，做最终人工裁定。
```

**English**:

```text
I need to re-review paper pairs that look plagiarized but weren't caught by verbatim matching. Enable LLM semantic review:

1. Copy examples/my_llm.py and set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL (any OpenAI-compatible service).
2. Run `paper-audit corpus-scan <dir> --llm-cmd 'python3 examples/my_llm.py' --out corpus_report.md`.
3. Value-reuse candidates are judged by the LLM (same experiments, re-arranged?); confirmed → MEDIUM, unrelated → dropped.
4. For any remaining INFO value-reuse candidates, lay out both papers' tables side by side for a final human call.
```

---

## 场景 4 · 位图表格视觉复核（配合 VLM）

**适合**：结果表被做成位图切片、`find_tables` 读不出数字时，用视觉模型读表做辅助证据。

**中文提示词**：

```text
这篇论文的结果表是位图切片，请用 paper-audit 的视觉兜底读表：

输入：<论文 PDF 路径>

要求：
1. 跑 `paper-audit check --pdf <路径>`，引擎会渲染位图表格页到 visual_forensics/*.png；
2. 用你自己的视觉能力直接读这些 PNG，把关键数字转录出来；
3. 若想全自动，接 --vlm-cmd（参考 examples/my_vlm.py）；
4. 把「读出的数字」和正文声称的数字做一致性核对，矛盾点标出来。
```

**English**:

```text
This paper's result tables are bitmap slices. Use paper-audit's visual fallback to read them.

Input: <PDF path>

Please:
1. Run `paper-audit check --pdf <path>` — bitmap table pages render to visual_forensics/*.png.
2. Read those PNGs with your own vision and transcribe the key numbers.
3. For full automation, wire up --vlm-cmd (see examples/my_vlm.py).
4. Cross-check transcribed numbers against the prose claims and flag contradictions.
```

---

## 场景 5 · 原始数据 + 绘图脚本复现（把「疑似占位图」做成硬证据）

**适合**：作者能提供原始数据和绘图脚本时，做「重跑复现、逐点比对」的最后一层取证。

**中文提示词**：

```text
作者提供了论文的原始数据和绘图脚本，请用 paper-audit 做复现取证：

1. 把数据文件（.npy/.npz/.csv/.json）和绘图脚本（按 --dump 协议）放进一个目录；
2. 跑 `paper-audit check --pdf <路径> --raw-data <数据目录>`；
3. 引擎会重跑脚本得到「真实应有曲线」，和论文里实际呈现的曲线逐点比对；
4. 形状显著偏离 → HIGH「复现曲线与论文曲线显著不符」；吻合 → 记入「复现通过」证据。
```

**English**:

```text
The author provided raw data and plotting scripts. Run paper-audit reproduction forensics:

1. Put the data files (.npy/.npz/.csv/.json) and plotting scripts (with --dump protocol) into one dir.
2. Run `paper-audit check --pdf <path> --raw-data <data dir>`.
3. The engine reruns the scripts to get the "true" curves, then diffs them point-by-point against the curves shown in the paper.
4. Shape divergence → HIGH reproduction mismatch; match → recorded as "reproduced" evidence.
```

---

## 通用备注

- **保密**：`--overleaf` / `--github` / `--source-papers` / `--vlm-cmd` / `--llm-cmd` 会把内容交给工具或云端模型。
  在投论文、未公开数据默认只本地处理；确需联网时先判断哪些内容会出境。
- **阈值**：全部可通过 `.paperaudit.yml`（见 `paperaudit.yml.example`）按需调整。
- **复核链**：`--review review.json` 可把「检出 → 复核 → 降级证据」持久化，报告可复现。
