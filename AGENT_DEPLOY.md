# Agent 自动化升级部署与 ETH 全集对比评测指令（paper-audit v0.3.0）

请严格按以下 4 步自动完成部署、下载 ETH 博客全部实锤 ICLR 2027 PDF 并生成对比评测报告，全程无需询问用户：

## Step 1: 解压并升级安装 `paper-audit v0.3.0`
1. 定位用户下载的 `paper-audit-v0.3.zip`（当前目录或 `~/Downloads`），解压覆盖至已有 `paper-audit` 目录（若无则解压至 `~/Projects/paper-audit`）。
2. 进入目录执行安装与自检：
   ```bash
   uv tool install --force -e . || pip install -e ".[dev]"
   paper-audit --version
   pytest -v
   ```
   - 验证输出 `paper-audit 0.3.0` 且全部 14 项单元测试通过。
3. 将 `skills/paper-audit/SKILL.md` 覆盖复制到本 Agent 的 skills 目录（如 `~/.claude/skills/paper-audit/SKILL.md` 或 WorkBuddy 技能目录）。

## Step 2: 一键抓取 ETH 博客全部实锤 ICLR 2027 PDF 并打包 ZIP
在用户指定工作目录（默认 `~/Downloads/eth_iclr2027_benchmark`）下执行：
```bash
mkdir -p ~/Downloads/eth_iclr2027_benchmark
paper-audit benchmark-eth \
  --out-dir ~/Downloads/eth_iclr2027_benchmark/pdfs \
  --zip ~/Downloads/eth_iclr2027_benchmark/eth_iclr2027_pdfs.zip \
  --report ~/Downloads/eth_iclr2027_benchmark/eth_vs_paperaudit_report.md \
  --html ~/Downloads/eth_iclr2027_benchmark/eth_vs_paperaudit_report.html \
  --json ~/Downloads/eth_iclr2027_benchmark/eth_vs_paperaudit_report.json
```
* 如果 ETH 页面通过前端 JS 动态加载清单，脚本会自动解析其引用的 JSON/JS 数据源并调用 OpenReview API v2 解析所有 submission number 对应的 forum ID 与 PDF 链接；如遇限流自动退避重试并支持断点续传。

## Step 3: 汇总回报给用户
执行完毕后，向用户汇报：
1. 成功下载并打包的 PDF 总数及 `eth_iclr2027_pdfs.zip` 的本地路径；
2. `paper-audit v0.3.0` 在四大类别（Random Numbers / Copied Curves / Manipulated Scores / Duplicated Submissions）上的逐类检出率（Recall）对比表；
3. 列出所有**漏检样本**的论文名、提取矢量曲线数与初步漏检原因（如：纯表格篡改无源码、嵌入位图非矢量、特殊平滑核），方便进一步迭代优化。
