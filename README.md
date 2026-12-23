# paper-audit (v0.3.1)

面向计算机顶会（ICLR / NeurIPS / ICML / KDD / WWW 等）的**投稿前数据真实性与一致性自检工具**。

在完整吸收 ETH Zurich SRI Lab 对 ICLR 2027 全部 65 篇实锤异常论文的取证范式基础上，进一步补齐了**无种子依赖的统计/几何硬核取证**与**白盒源码/LaTeX/Excel/跨库查重能力**。

## v0.3.2：生成代码反解 + 外部真值库 + 文本图表一致性

对齐 ETH 博客对「Random Numbers」「Manipulated Scores」实锤的核心方法，但不走「穷举 seed」的弯路，改为识别**语义指纹**与**纯内部算术验证**：

- **生成代码反解**（`analyzers/generation_pattern.py`）：①seed 区分度「数量级断层」（正确 seed 残差比次优小 20x+，ETH 反复强调的「wrong seed is 10^6x worse」信号）；②圆参数检测（趋势参数取整，ETH 的 round numbers 信号）；③连续区块分配（同一 seed 流连续区块分给不同方法，BRIDGE/ENGRAM 手法）。
- **外部真值库**（`analyzers/truth_fetcher.py`）：两层设计——静态精简索引 `baselines.json`（只存「实际对比过」的 baseline）+ 动态按需抓取器（baseline 不在索引时自动 OpenAlex/Crossref/arXiv 定位→下载→抽真值→对表）。解决「Manipulated Scores」需要外部真值的短板，但不囤积、不成为本地负担。
- **文本↔图表一致性**（`analyzers/text_figure_consistency.py`）：代码抽「事实卡」+ 可插拔 LLM 判「语义矛盾」，默认离线只产事实卡，注入 llm_caller 后自动判矛盾。
- **统计显著性检验**（`analyzers/statistical_forensics.py`）：Benford 首位数字卡方 + 末位数字分布异常，防「险胜」硬核版。
- **跨论文位图比对**（`pdf_bitmap_forensics.analyze_corpus_bitmaps`）：补「纯位图论文之间复制同一张图」的 Copied Curves 第二缺口。

## v0.3.1：纯 PDF 表格取证（把「靠纪律」变成「靠代码」）

此前 `check --pdf` 只跑矢量曲线/散点/误差带取证，结果表的 8 类数值一致性检测仅在提供 Overleaf/LaTeX 源码时触发，导致「只给 PDF 就只分析图」。v0.3.1 修掉这一结构性缺口：

- 新增 `analyzers/pdf_table_forensics.py`：用 PyMuPDF `page.find_tables()` 提取纯 PDF 结果表，自动展开多行 cell、识别表头、兼容 `71.2±2.6%`、`0.891 [0.848, 0.927]`、`1.5×` 等写法，转成与 LaTeX 路径相同的 `ParsedTable`。
- 复用既有 8 类表内取证：Avg/Mean 算术、加粗非极值、GRIM 离散可行性、离散比例 0/5 与偶数网格孤立值、连续指标末位卡方、P/R/F1 代数闭合、跨行小数尾数碰撞、跨行常量差值。
- JSON 新增 `stats.pdf_tables_checked`，Markdown/HTML 总览显式报告「纯 PDF 表格取证」覆盖数；告警统一标 `pdf_table_forensics` 与「需视觉复核」。
- **有意不跑跨表一致性**：PDF 表头语义不稳、同一方法在主表/附录不同设置下数值本就不同，实测 TRIAGE PDF 会产生 13 条全假 HIGH。
- 门槛：仅纳入「≥2 数据行 × ≥2 数值列」的表，避免把附录参数表当结果表。
- 回归测试 18 项（原 14 + 新增 4，含 CLI 端到端）。

## v0.3.0 核心升级一览

1. **四阶段 FFT 伪随机数取证引擎（覆盖 ETH 全部 Random Numbers 变体）**
   - 种子库涵盖 NumPy `RandomState`、`default_rng` 与 Python 原生 `random.Random`（72 个高频种子，流长 `4096`）。
   - 新增 **指数包络白化**（`res / exp(a*t)`）：精准抓出衰减噪声型假曲线（如 IBEC-MVC 的 `exp(-t/tau)*randn`）。
   - 扩展 **逆 EMA / AR(1) 白化**（$\alpha \in \{1.0, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2\}$）与 **滑动平均/高斯平滑 PRNG 卷积库**（抓出 Agent-Reflex、BRIDGE、ENGRAM）。
   - 多窗口尾段 `np.linspace` 检测（15% / 25% / 35% 尾段）。
2. **PDF 矢量散点图取证（覆盖 AIS-Bench / TRIAGE）**
   - 自动提取 PDF 矢量圆点/标记序列：
     - **跨系列共享 X 轴异常检测**（零种子依赖，直接拦截不同方法散点共用相同 X 坐标）。
     - **散点 PRNG 爆破**：同时检测均匀 `rand`、正态 `randn` 以及 `log(y)` 对数变换后的 **`lognormal` 分布**。
3. **误差阴影带取证（覆盖 GreenVNF 恒定方差带）**
   - 直接解析 `plt.fill_between` 生成的闭合填充多边形，自动计算每点半宽并拦截“全曲线恒定不变的假 `±std` 阴影带”（零种子依赖）。
4. **篇内 & 跨论文曲线复刻/线性缩放查重（覆盖 Copied Curves / Duplicated Submissions）**
   - 篇内自动计算所有跨图/跨色矢量曲线的去趋势残差相关性矩阵（对任意线性缩放 $a \cdot y + b$ 如乘以 `13/11` 完全不变）。
   - 新增 `paper-audit corpus-scan <pdf_dir>`：对整个 PDF 文件夹建立矢量曲线指纹库，自动揪出跨论文曲线抄袭与兄弟投稿。
5. **一键 ETH ICLR 2027 实锤集拉取与对比评测 (`paper-audit benchmark-eth`)**
   - 自动从 ETH SRI Lab 博客解析全部实锤论文清单 → 经 OpenReview API 批量下载 PDF 并可选打包为 `.zip` → 自动逐篇运行 `paper-audit` + 跨库扫描 → 生成与 ETH 结论逐篇对照的 Markdown/HTML 评测报告。

## 快速上手

```bash
unzip paper-audit-v0.3.zip
cd paper-audit
uv tool install --force -e .

# 1. 审计单篇 PDF 或 OpenReview 链接
paper-audit check --pdf "https://openreview.net/forum?id=pIJ0FMoWhq" --html report.html

# 2. 一键下载 ETH 博客全部实锤 ICLR 2027 PDF、打包 zip 并输出对比评测报告
paper-audit benchmark-eth --out-dir ./eth_iclr2027_pdfs --zip ./eth_iclr2027_pdfs.zip --report ./eth_vs_paperaudit.md

# 3. 跨论文批量扫描（检测跨论文复制曲线 / 兄弟投稿）
paper-audit corpus-scan ./eth_iclr2027_pdfs --out ./corpus_report.md
```
