# 如何发挥 paper-audit 的最强性能

> 面向想把审计做到最深的老师。**大多数老师不需要读本文**——默认路径零配置即可用。本文讲清楚「输入给什么、开哪些开关、接什么模型」，让同一套工具发挥出最强的取证能力。

---

## 先说结论：输入源越全越好，但有三层限定

「输入越全效果越好」**方向对**，但直接这么说会误导老师。准确表述是：

1. **它是「分层解锁」，不是「堆数量」**。每一类输入解锁一类「只有它能做」的取证，缺哪一层那一类就永远做不到（见下节）。所以「越全」的本质是「解锁越深」，而不是「多传几个文件显得勤快」。
2. **「全」必须指「每一源都完整」**。比如只给一个 `.tex` 却漏了 `figures/` 图片素材，位图取证照样落空；给了代码仓库却没有数据文件，数据泄漏也查不了。**残缺的源等于没给**。
3. **全量输入 ≠ 全自动，也不替代人工，且有保密边界**。引擎能自动的是「确定性取证」；覆盖清单里 ③ 正文对账、⑥ 方法学、⑧ 理论自洽、⑨ 优化推导等，始终要 skill + 智能体 + 人工完成。输入给全了，是把「引擎自动能查的」和「人工能核对的素材」都备齐，不是「引擎替你全做完」。同时要守保密红线（见第七节）。

---

## 一、输入源分层：每一层解锁一类专属取证

按「解锁深度」从浅到深四层。**做最强性能时，四层一起给全。**

| 层 | 给什么 | 解锁的取证能力 | 缺它会漏掉什么 |
|---|---|---|---|
| **L1** | 论文 PDF | 矢量曲线 PRNG 指纹、位图近重复/逐像素差分、PDF 表格提取、参考文献四元组核验、p 值理论下限、位图曲线重建、位图表格渲染兜底 | ——（最基础，必给） |
| **L2** | LaTeX 源码 + `figures/` 全部图片素材 | 精确表格算术（GRIM/加总/跨表一致性）、`bib`↔`\cite` 全量比对、正文事实卡抽取、正文↔表格语义判断（`--llm-cmd`）、图文件的矢量取证（`.pdf`/`.svg`/`.tikz` vs 位图） | 只剩「黑盒 PDF 提取」的近似，做不到精确表格算术与全量引文比对 |
| **L3** | 实验代码仓库 | AST 代码追踪、核心模块存在性、notebook 残留指标对账、Excel 原始数据取证、数据泄漏检测、复现命令生成 | 永远无法追溯随机种子与数据血缘 |
| **L4** | 原始数据 + 绘图脚本（`--raw-data <目录>`） | **终极取证（已内置）**：重跑复现、曲线逐点比对、真随机性核验 | 只能「疑点生成」，无法「实锤复现」 |

**关键提醒（每源要完整）**：
- L2 一定要连 `figures/` 一起打包（只给 `.tex` 不算给了图）。
- L3 一定要含数据文件与依赖清单（空壳仓库是审计的常见红灯，但也会让「溯源」落空）。
- L4 是「索要清单」的目标：审计发现曲线/表格可疑时，向作者或学生索要原始数据（`.npy`/`.csv`）与绘图脚本，把「疑似占位图」变成「可复现核对」。用法：`paper-audit check --pdf paper.pdf --raw-data ./raw_data`（数据文件按 1D→单曲线 / 2D(N,2)→(x,y) / 2D(N,K>2)→K 条曲线的约定；脚本须实现 `--dump out.json` 点序列协议，示例 `examples/reproduce_example.py`）。引擎归一化逐点比对论文呈现曲线与重跑曲线，形状显著偏离即 🔴 HIGH。

---

## 二、联网核验：别默认 `--offline`

引文真实性与基线溯源**必须联网**。很多人图快用 `--offline`，等于把两项关键取证关掉：

- **参考文献四元组核验**（标题 + 首作者 + 年份 + 出处）：默认联网，对照 OpenAlex/Crossref；能揪出「同标题、错作者/错年份」的张冠李戴。
- **基线真值溯源** `--fetch-truth`：定位 baseline 源论文的 title/doi/venue/year（数值真值人工录入或走下一节的源论文对表）。

**做最强性能：不要 `--offline`。**

---

## 三、构建自己的真值库 + 补全 baseline 源论文

- **默认「压基线」对表（推荐）**：第一轮评估后，报告会列出「待提供源论文清单」（识别出的 baseline 方法名）。把这几个 baseline 的**源论文 PDF**放进一个目录，用 `--source-papers <dir>` 重跑，引擎自动抽源论文表格数值与主论文逐格对表，报「只降不升」（ETH HiKGR 手法）与大面积不一致。
- **私有真值库（反复复用）**：如果长期审同一领域，可维护一份私有基线真值 JSON（`~/.config/paper-audit/truth_index/baselines.json`，环境变量 `PAPER_AUDIT_TRUTH_INDEX` 可指向它），避免每次重新找源论文。格式见 `src/paper_audit/data/truth_index/baselines.json.example`。

---

## 四、注入大模型：qwen3.8-max / Qwen4-Max + PaddleOCR-VL

**默认零配置的替代**：宿主智能体（WorkBuddy/Codex）本就在跑视觉大模型，skill 会指挥它直接用自身视觉读 `visual_forensics/*.png`，无需任何 key。只有想**全自动、可脚本化、批量跑**时才需要下面的显式注入。

推荐组合（大陆可直连、图/表理解国内第一梯队）：

| 环节 | 模型/工具 | 接入方式 |
|---|---|---|
| 正文↔表格语义矛盾 | `qwen3.8-max` / Qwen4-Max（文本） | `--llm-cmd 'python3 examples/my_llm.py'` |
| 读位图表格页 | `qwen-vl-max` / Qwen3-VL（视觉） | `--vlm-cmd 'python3 examples/my_vlm.py {image}'` |
| 表格数字精确转录 | PaddleOCR-VL（免费，OmniDocBench 领先） | 可选增强，见 `examples/README.md` |

数据要**完全不出境**时，自部署开源 `Qwen3-VL-32B`（显卡够用 235B）。

---

## 五、阈值调优 + review 留痕 + 迭代闭环

- **阈值调优**：在论文目录放 `.paperaudit.yml`（字段见 `examples/paperaudit.yml.example`）。例如审同一批风格的数据，可把位图近重复判定 `bitmap_dhash_hamming` 调得更严或更松。
- **review 留痕**：把每条「检出→复核→降级证据」写成 `review.json` 回填（`--review`），降级证据进报告与 JSON，可复现、不靠记忆。
- **迭代闭环**：最强性能不是一次跑完，而是**「第一轮 → 按清单补齐输入/源论文 → 重跑 → 回填 review」**循环，直到覆盖清单 ①–⑪ 全部打勾。

---

## 六、运行环境完备

引擎核心取证依赖 `PyMuPDF`（PDF 全部能力）与 `scipy`（统计/优化）。用 `paper-audit init` 或 `uv` 装全依赖；缺 `PyMuPDF` 时 PDF 取证整体失效、缺 `scipy` 时部分统计退化。**做最强性能前，确认依赖装全**。

---

## 七、校准与保密边界

- **校准召回率**：`paper-audit benchmark-eth` 子命令可一键复现 ETH ICLR 2027 实锤样本，用于校准本机召回率、验证阈值是否合适。
- **保密边界（重要）**：全量输入意味着把论文、源码、原始数据、baseline 论文一并交给工具或宿主智能体处理。**在投论文、未公开数据、学生材料默认只本地处理**；确需联网（引文核验、`--fetch-truth`、接入云端 VLM）时，先判断哪些内容会出境，敏感材料走自部署模型或仅本地离线跑。

---

## 八、完整示例命令（复制即用）

可直接复制 `examples/` 下的脚本，三个档位：

```bash
# 快速档：仅 PDF（黑盒取证）
paper-audit check --pdf ./paper.pdf --json audit.json --out report.md

# 全量档：PDF + LaTeX 源码 + 代码仓库 + 联网 + 文本语义判断
paper-audit check \
  --pdf ./paper.pdf \
  --overleaf ./paper_src \
  --github ./code \
  --llm-cmd 'python3 examples/my_llm.py'

# 最强档：再叠加视觉批量读图 + baseline 源论文对表 + 阈值 + review 回填
paper-audit check \
  --pdf ./paper.pdf \
  --overleaf ./paper_src \
  --github ./code \
  --source-papers ./baseline_pdfs \
  --llm-cmd 'python3 examples/my_llm.py' \
  --vlm-cmd 'python3 examples/my_vlm.py {image}' \
  --config .paperaudit.yml \
  --review review.json
```

一键脚本见 `examples/run_audit.sh`；各模型接法、PaddleOCR-VL 提取层、环境变量说明见 `examples/README.md`。
