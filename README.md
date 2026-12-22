# paper-audit

面向计算机顶会（ICLR / NeurIPS / ICML / KDD / WWW 等）的**投稿前数据真实性与一致性自检工具**。

针对双输入场景设计：只需提供 **Overleaf 链接（或源码 `.zip`）** + **GitHub 仓库链接**，即可由本地确定性取证引擎与任意 AI Agent（WorkBuddy / Claude Code / Cursor 等）协同完成全自动体检。

## 核心能力

1. **矢量 PDF 与 TikZ 伪随机数取证 (`vector_prng`)**
   - 直接解析 PDF 矢量路径与 PGFPlots `\addplot` 精确坐标，通过正交多项式子空间投影扣除平滑趋势（同时支持一阶差分检测 `cumsum` 随机游走），与高频 NumPy/Python PRNG 种子流比对，拦截 AI 生成占位图。
   - 自动验算“粗均值线 vs. 多条细单次运行线”算术一致性，以及曲线尾部异常 `np.linspace` 直线段。
2. **PNG/JPG 位图与 Excel 源文件取证 (`raster_image`)**
   - 检查图片元数据中的后期修图软件痕迹（Photoshop / GIMP 等）。
   - 64-bit 感知哈希跨图比对，自动识别直接复用、水平/垂直镜像翻转与 180° 旋转复用。
   - 扫描 `.xlsx` 单元格公式，精准拦截 `=RAND()` 随机公式及硬编码加减乘除推演公式（如 `=B2+0.3`）。
3. **CS-Aware 防误报表格取证 (`table_forensics`)**
   - **离散网格感知**：对 `Acc / Recall / Hit@K / F1` 等有界离散比例指标，绝不误报因测试集规模 $N$ 与种子数 $M$ 导致的 `0/5` 尾数聚集；反而自动推断列内离散网格，揪出孤立打破网格的手改数字（并支持通过 `.paperaudit.yml` 指定已知测试集样本量开启精确 GRIM 检验）。
   - **区块级有序尾数碰撞**：避免生日悖论噪音，仅在跨行连续 $\ge 4$ 列出现“整数位不同但末两位小数完全一致”或“恒定常量偏移”时触发高危红灯。
   - **表内与跨表对账**：自动重算 `Avg/Mean` 列、核验 `\textbf{}` 最优性、验算 `P/R/F1` 代数闭环、比对主表与消融表同名方法数值，并扫描 `.tex` 注释中的 `placeholder / fake / todo` 残留。
4. **代码仓库 AST 与 Notebook 残余取证 (`repo_ast`)**
   - 静态扫描绘图脚本中的随机数调用与超长硬编码数组（概念示意图可在文件头标注 `# @schematic` 豁免）。
   - 自动提取散落在 `.ipynb` 输出单元格中的真实评测指标，供人工或 Agent 核对。
5. **参考文献幻觉核验 (`bib_verifier`)**
   - 调用 OpenAlex / Crossref 公开接口核验 `.bib` 标题真实性（仅发送标题，绝不上传正文；支持 `--offline` 彻底断网运行）。

---

## 快速安装与使用

### 1. 本机安装（推荐 `uv`）

```bash
unzip paper-audit.zip
cd paper-audit

# 以全局命令行工具安装（可编辑模式）
uv tool install -e .

# 或使用常规 pip 安装
pip install -e .
```

### 2. 一次性初始化（约 1 分钟）

```bash
# 登录 GitHub CLI（用于无感拉取私有仓库）
gh auth login

# 运行向导（可选填 Overleaf Session Cookie 或 Git Token；跳过也支持直接拖入 Overleaf .zip）
paper-audit init
```

### 3. 命令行直接体检

```bash
# 导师审阅模式（输出 Markdown + 可打印 HTML 报告）
paper-audit check \
  --overleaf "https://www.overleaf.com/project/xxxxxxxx" \
  --github "https://github.com/student/paper-repo" \
  --role advisor \
  --out report.md \
  --html report.html

# 学生投稿前自检模式（使用 Overleaf 导出的 zip + 当前本地代码目录）
paper-audit check \
  --overleaf ./overleaf_source.zip \
  --github . \
  --role student
```

### 4. 接入 AI Agent（WorkBuddy / Claude Code / Cursor）

将项目内的 `skills/paper-audit/` 文件夹复制到你的 Agent 技能目录（例如 `~/.claude/skills/paper-audit/` 或 WorkBuddy 本地 skills 目录）。

随后在对话框中只需直接粘贴两个链接：

> “帮我用 paper-audit 审查这篇投稿：
> Overleaf: `https://www.overleaf.com/project/xxxxxx`
> GitHub: `https://github.com/student/paper-repo`”

---

## 一键推送到你的 GitHub（供实验室与同行 `uvx` 复用）

```bash
cd paper-audit
bash scripts/push_to_github.sh roma-ai-lab/paper-audit
```

推送成功后，课题组学生或其他老师无需下载源码，一行命令即可免安装运行：

```bash
uvx --from git+https://github.com/roma-ai-lab/paper-audit paper-audit check \
  --overleaf ./submission.zip \
  --github . \
  --role student
```

## 运行单元测试

```bash
pip install -e ".[dev]"
pytest -v
```
