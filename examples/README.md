# examples/ —— 复制即用的示例

本目录放「照着复制就能跑」的完整示例，覆盖从快速到最强的各个档位。完整方法论见仓库根 `ADVANCED.md`。

## 文件清单

| 文件 | 作用 | 配套参数 |
|---|---|---|
| `my_llm.py` | 接任意 OpenAI 兼容文本大模型，判正文↔表格语义矛盾 | `--llm-cmd` |
| `my_vlm.py` | 接任意 OpenAI 兼容视觉大模型，读位图表格页 | `--vlm-cmd` |
| `run_audit.sh` | 三档位一键脚本 | —— |
| `paperaudit.yml.example` | 阈值配置示例 | `--config` |

## 三个档位

### 快速档（仅 PDF，黑盒取证，零配置）

```bash
paper-audit check --pdf ./paper.pdf --json audit.json --out report.md
# 或
./run_audit.sh fast ./paper.pdf
```

只做 PDF 层能拿到的取证：矢量曲线 PRNG 指纹、位图差分、PDF 表格提取、引文四元组、p 值可行性、位图曲线重建、位图表格渲染兜底。**不需要任何 API key。**

### 全量档（PDF + LaTeX + 代码 + 联网 + 文本语义）

先配好 `my_llm.py` 的 key：

```bash
pip install openai
export LLM_API_KEY=sk-xxxx
export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1   # 阿里云百炼
export LLM_MODEL=qwen-plus
```

再跑：

```bash
paper-audit check \
  --pdf ./paper.pdf --overleaf ./paper_src --github ./code \
  --llm-cmd 'python3 examples/my_llm.py' \
  --json audit.json --out report.md
# 或
./run_audit.sh full ./paper.pdf ./paper_src ./code
```

> `--overleaf` 传 LaTeX 源码目录（含 `figures/` 图片素材），`--github` 传代码仓库（含数据文件）。两个都要「完整」，残缺等于没给。

### 最强档（再叠加视觉读图 + baseline 源论文对表 + 阈值 + review）

配好 `my_vlm.py` 的 key：

```bash
export VLM_API_KEY=sk-xxxx
export VLM_MODEL=qwen-vl-max
```

再跑：

```bash
paper-audit check \
  --pdf ./paper.pdf --overleaf ./paper_src --github ./code \
  --source-papers ./baseline_pdfs \
  --llm-cmd 'python3 examples/my_llm.py' \
  --vlm-cmd 'python3 examples/my_vlm.py {image}' \
  --config .paperaudit.yml \
  --review review.json \
  --json audit.json --out report.md
# 或
./run_audit.sh max ./paper.pdf ./paper_src ./code ./baseline_pdfs
```

- `--source-papers ./baseline_pdfs`：把 baseline 的源论文 PDF 放进去，自动「压基线」对表。
- `--vlm-cmd`：批量读渲染出的位图表格页，结果落盘 `vlm_review.json`，只作辅助证据。
- `--config .paperaudit.yml`：调阈值（见 `paperaudit.yml.example`）。
- `--review review.json`：回填「检出→复核→降级证据」，格式 `{"rules": [{"uid": "#1", "status": "downgraded", "evidence": "..."}]}`。

## 环境变量速查

| 变量 | my_llm.py | my_vlm.py | 说明 |
|---|---|---|---|
| `LLM_API_KEY` / `VLM_API_KEY` | 是 | 是 | API key |
| `LLM_BASE_URL` / `VLM_BASE_URL` | 是 | 是 | 默认阿里云百炼兼容地址 |
| `LLM_MODEL` / `VLM_MODEL` | 是 | 是 | 默认 `qwen-plus` / `qwen-vl-max` |

其他 OpenAI 兼容服务（DeepSeek、硅基流动、OpenAI、自部署 vLLM 等）只需改 `*_BASE_URL` 与 `*_MODEL`，脚本本体不用动。

## 可选增强：PaddleOCR-VL 表格数字精确转录

通用 VLM 读「趋势/一致性」够用，但「表格单元格数字的精确转录」不是它最强项。若特别看重数字精度，可叠一个免费专用提取层：

> **PaddleOCR-VL**（开源，OmniDocBench 领先）把位图表格转成 HTML/Markdown 单元格，再交给 `--vlm-cmd` / 宿主智能体做「原图 + 提取结果 + 正文段落」的一致性判断。

接入方式随 PaddleOCR 官方更新而变，本目录不内置可能过期的脚本，请以 [PaddleOCR 官方文档](https://github.com/PaddlePaddle/PaddleOCR) 为准。通用思路：

```
PaddleOCR-VL：visual_forensics/*.png → 结构化单元格
    ↓
--vlm-cmd / 宿主智能体：原图 + 提取结果 + 正文段落 → 判一致性
    ↓
人工：关键数字二次独立核验
```

## 关于保密

`--overleaf` / `--github` / `--source-papers` / `--vlm-cmd` 会把论文、源码、数据交给工具或云端模型处理。**在投论文、未公开数据、学生材料默认只本地处理**；确需联网或接云端 VLM 时，先判断哪些内容会出境，敏感材料走自部署模型或仅本地离线跑。
