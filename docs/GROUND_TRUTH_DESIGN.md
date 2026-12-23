# 外部真值库 · 设计文档

> paper-audit 补「Manipulated Scores」短板的最终方案。孙教授 2026-12-23 确认方向。
> 核心目标：**精简、有效、可扩展，不成为本地存储/维护负担**。

---

## 一、为什么不做「大而全」的静态库

孙教授实验室学生领域宽（agent 大模型、图学习，覆盖 ICML/ACL/KDD/VLDB/ICDM 等），baseline 散落在几百篇论文里。预先囤积要么囤不全、要么囤太大成负担。

正确形态是**两层**：

```
┌─────────────────────────────────────────────────────────┐
│  静态索引层（精简）                                        │
│  baselines.json —— 只存「最近一年实际对比过的 baseline」     │
│  方法名 → 源论文定位 → 关键指标真值                          │
│  几十条 baseline、几百个数值，一个 JSON，几十 KB             │
├─────────────────────────────────────────────────────────┤
│  动态抓取器层（按需，长期更重要）                            │
│  新论文 baseline 不在索引 → 自动：                           │
│  ① 识别 baseline 名（从 .tex 表格 / .bib / 正文）           │
│  ② 定位源论文（OpenAlex/Crossref/arXiv，复用 bib_verifier）  │
│  ③ 下载源论文 PDF                                          │
│  ④ 抽真值（复用 pdf_table_forensics）                       │
│  ⑤ 逐格对表 → 报差异                                        │
│  ⑥ 结果回填索引（去重、增量）                                │
└─────────────────────────────────────────────────────────┘
```

---

## 二、静态索引层（已完成 v1）

文件：`truth_index/baselines.json`

已从 3 个有真实 baseline 对比的项目提取：

| 项目 | 领域 | baseline 数 | 真值状态 |
|---|---|---|---|
| KDD27_Rouxi | 图持续学习 | 5（ER-GNN/EWC/PI-GNN/LoRA Expert/Task Arithmetic） | 数值占位 |
| IJCAI CoMemGraph | agent 持续学习 | 10（ReAct/Reflexion/MemoryBank/A-MEM/LifeMem/ExpeL/Full History/Vector-RAG/Trainable GM/ReasoningBank/Memento） | 数值占位 |
| VLDB27-GED | 图编辑距离 | 17（Hungarian/VJ/A*-Beam/BRANCH/LP-GED-F2/Softassign/GNCCP/IPFP/Noah/GENN-A*/MATA*/GedGNN/GraphEdX/DiffGED/GRAIL-Mix 等） | 有真实数值 |

其余项目（ACL Ming Wan 机制分析、ICML-A/B 理论审计、TAMA-TE 机制分析）没有「baseline 方法对比表」，不纳入——这是刻意精简的体现。

### 关键设计：真值状态标注

`baselines.json` 里每条带 `note` 标注真值是否真实。这反而是打假工具最宝贵的元数据：
- 学生论文里 `\sun{these values are not real!}`、`--` 占位符 = 「数值尚未填、非真实结果」
- 打假时可据此区分「占位符（需催学生填真数）」vs「已填但可能篡改（需对表真值）」

---

## 三、动态抓取器层（任务 17，实现中）

### 数据流

```
输入：一篇新论文（PDF 或 LaTeX 项目）
   │
   ▼
① 提取 baseline 清单
   └ 复用 table_forensics 的 ParsedTable：识别「对比表」里的方法名列
   └ 或从 .bib / 正文 Baselines 段落正则提取方法名 + \cite 键
   │
   ▼
② 对每个 baseline，查本地索引 baselines.json
   ├─ 命中 → 用本地真值，跳过抓取
   └─ 未命中 → 进入按需抓取
   │
   ▼
③ 定位源论文（复用 bib_verifier 的 OpenAlex/Crossref）
   └ 扩展：提取 DOI / arXiv ID / open_access 下载链接
   │
   ▼
④ 下载源论文 PDF（arXiv 或 OA 直链）
   │
   ▼
⑤ 抽真值（复用 pdf_table_forensics.analyze_pdf_tables）
   └ 从源论文 PDF 提取对比表数值
   │
   ▼
⑥ 逐格对表
   └ 学生论文的 baseline 数值 vs 源论文真值
   └ 报差异：篡改 / 整数偏移 / 精确减 0.1 / 平均值不符（复用 score_manipulation）
   │
   ▼
⑦ 回填索引（去重、增量写 baselines.json）
```

### 复用清单（已有基础设施）

| 环节 | 复用 | 状态 |
|---|---|---|
| 定位源论文 | `bib_verifier.py`（OpenAlex/Crossref） | ✅ 已存在，需扩展提取 DOI/arXiv |
| 抽 PDF 表格 | `pdf_table_forensics.py`（fitz find_tables） | ✅ 已存在 |
| 分数篡改检测 | `score_manipulation.py`（Avg 算术/整数偏移/精确减 0.1） | ✅ 已存在 |
| 险胜检测 | `sweeping_win.py` | ✅ 已存在 |
| 缺的编排 | baseline 名识别 + 抓取 + 对表 + 回填 | ⬜ 本次实现 |

---

## 四、实现顺序（按孙教授圈定）

1. ~~静态索引 baselines.json~~ ✅
2. **按需抓取器**（本任务）
3. 文本↔图表一致性（下一项）
4. 生成代码反解（下一项）
5. 跨论文位图比对、统计显著性、生成器家族扩充（增量）

---

## 五、待确认/风险

- **A-MEM 的 cite 键不完整**（`xumem` 而非标准键），抓取时需按方法名检索补全定位。
- **arXiv 下载可能遇到反爬**（同 OpenReview），需慢速/登录态策略（已有经验）。
- 源论文若是**付费墙**（Elsevier/Springer 非 OA），拿不到 PDF 时退化为「只比对标题/摘要/已公开的 benchmark 真值」，并明确标注「真值来源不完整」。
