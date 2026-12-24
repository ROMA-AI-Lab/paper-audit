# paper-audit 进阶升级指南

> 本文写给「想更深、想全自动、想接自己的大模型」的老师。**大多数老师不需要读本文**——默认路径零配置即可用，见第一节。

## 一句话总览

paper-audit 把「读图复核」分成了**三层能力**，按投入从低到高：

| 层级 | 怎么用 | 是否需要 API key | 适合谁 |
|---|---|---|---|
| **第 1 层（默认）** | 宿主智能体自带视觉读图 | 否 | 所有老师 |
| **第 2 层（轻量）** | `--llm-cmd` 接文本大模型判正文↔表格矛盾 | 是 | 想加一层语义判断的老师 |
| **第 3 层（重度）** | `--vlm-cmd` 接视觉大模型批量读位图表格 | 是 | 想全自动、可脚本化的老师 |

---

## 一、默认能力怎么工作（为什么大多数老师不用折腾）

paper-audit 是一套 **skill**，几乎总是跑在 WorkBuddy / Codex / Claude Desktop 这类智能体里。这些智能体**本身就在用视觉大模型**。所以引擎做了两件事：

1. **确定性取证**（不需要任何模型）：PRNG 指纹、逐像素差分、理想函数拟合、表格算术、p 值理论下限……这些都是纯代码、可复现的硬证据；
2. **渲染兜底图**：把「结果表是位图切片、机器读不出」的页面按 3× 渲染成高清 PNG，落盘到 `visual_forensics/`。

第 2 步之后，**skill 会指挥宿主智能体「用你自己的视觉能力打开这些 PNG 读图」**。这一步零配置、零 API key——智能体正在用的那个模型就是免费 VLM。所以：

> **只要老师的智能体能看图，就自动拥有了「视觉复核」能力，什么 key 都不用填。**

只有当老师想要「脱离智能体、脚本化批量跑」「接特定模型」「结果可复现留档」时，才需要下面的 `--llm-cmd` / `--vlm-cmd`。

---

## 二、两个可插拔接口的通用协议

引擎提供两个可插拔钩子，都遵循同一风格：**prompt 走 stdin，结果走 stdout**。

| 接口 | 占位符 | stdin | stdout | 用途 |
|---|---|---|---|---|
| `--llm-cmd '<cmd>'` | 无 | 判断提示词 | 矛盾 JSON 数组 | 正文声称 ↔ 表格数值语义矛盾 |
| `--vlm-cmd '<cmd>'` | `{image}` → PNG 绝对路径 | 审图提示词 | 读表 JSON | 读位图表格页 |

引擎会：
- 对 `--vlm-cmd`，把命令里的 `{image}` 替换成每张 PNG 的绝对路径，逐张调用；
- 把 stdout 原样记录进 `vlm_review.json`，并在报告的「视觉兜底清单」节附在对应图片下；
- **只把 VLM 结果当作 INFO 级「辅助证据」**，绝不据此升降任何确定性告警。

---

## 三、第 2 层：`--llm-cmd` 接文本大模型

示例：写一个 `my_llm.py`，用 OpenAI 兼容协议（阿里云百炼 / DeepSeek / 硅基流动 / OpenAI 等通用）：

```python
#!/usr/bin/env python3
# pip install openai
import os, sys
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ.get("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)
prompt = sys.stdin.read()          # 引擎把判断提示词从 stdin 送进来
resp = client.chat.completions.create(
    model=os.environ.get("LLM_MODEL", "qwen-plus"),
    messages=[{"role": "user", "content": prompt}],
)
print(resp.choices[0].message.content)   # 输出矛盾 JSON 数组到 stdout
```

用法：

```bash
export LLM_API_KEY=sk-xxxx
paper-audit check --overleaf ./paper_src \
  --llm-cmd 'python3 my_llm.py'
```

---

## 四、第 3 层：`--vlm-cmd` 接视觉大模型批量读位图表格

示例：写一个 `my_vlm.py`，同样走 OpenAI 兼容协议：

```python
#!/usr/bin/env python3
# pip install openai
import os, sys, base64
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["VLM_API_KEY"],
    base_url=os.environ.get("VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)
img = sys.argv[1]                 # 引擎把 {image} 替换成 PNG 绝对路径
prompt = sys.stdin.read()         # 审图提示词从 stdin 送进来
with open(img, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()
resp = client.chat.completions.create(
    model=os.environ.get("VLM_MODEL", "qwen-vl-max"),
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ]}],
)
print(resp.choices[0].message.content)   # 输出读表 JSON 到 stdout
```

用法：

```bash
export VLM_API_KEY=sk-xxxx
paper-audit check --pdf ./paper.pdf \
  --vlm-cmd 'python3 my_vlm.py {image}'
```

结果落盘 `vlm_review.json`，报告视觉兜底清单节里每个 PNG 下方会附上对应读图结果。

---

## 五、提取层：PaddleOCR-VL（表格数字精确转录，可选增强）

通用 VLM 做「读趋势、判一致性」够用，但「表格单元格数字的精确转录」不是它最强项。若特别看重数字精确转录，可在 `--vlm-cmd` 之外再叠一个专用提取层：

> **PaddleOCR-VL**（开源，免费）专做「表格/文档转结构化」，把位图表格转成 HTML/Markdown 单元格，再交给通用 VLM 或人工核对。

分工建议：

```
提取层（PaddleOCR-VL：位图表格 → 结构化单元格）
   ↓
理解层（--vlm-cmd / 宿主智能体：原图 + 提取结果 + 正文段落 → 判一致性）
   ↓
复核层（数字二次独立校验，标红人工审）
```

这一步不是必须，按对数字精度的要求决定是否叠加。

---

## 六、阈值与白名单配置 `.paperaudit.yml`

引擎阈值可配置。在论文目录下放一个 `.paperaudit.yml`（或 `--config` 指定），例如：

```yaml
thresholds:
  curve_correlation: 0.97      # 矢量曲线相关性阈值
  bitmap_dhash_distance: 2     # 位图近重复判定距离
  r2_ideal: 0.9995             # 位图曲线「贴合理想函数」R² 阈值
```

阈值含义与全部字段见 `README.md` 与 `src/paper_audit/config.py` 的 `DEFAULT_THRESHOLDS`。

---

## 七、真值索引（可选，进阶）

默认的「压基线」对表走 `--source-papers <dir>`（把 baseline 源论文 PDF 放进去自动对表，报「只降不升」），无需任何私有索引。若想维护一份**私有基线真值库**反复复用，可把真值索引 JSON 放到用户配置目录（`~/.config/paper-audit/truth_index/baselines.json`），并用环境变量 `PAPER_AUDIT_TRUTH_INDEX` 指向它；引擎在 `--fetch-truth` / 本地对表时读取。格式见 `src/paper_audit/data/truth_index/baselines.json.example`。

---

## 八、选型参考（2026-12）

- **图/表读图 + 一致性判断**：优先 `qwen-vl-max` / Qwen3-VL（大陆可直连、DocVQA/ChartQA 国内第一梯队）；数据要完全不出境可自部署 `Qwen3-VL-32B`。
- **表格数字精确转录**：`PaddleOCR-VL`（OmniDocBench 领先，免费）。
- **文本语义矛盾判断**：`qwen-plus` / `qwen-max` 即可，`--llm-cmd` 协议任意兼容 OpenAI 接口的模型都能接。
- **注意**：图文一致性恰是 VLM 最薄弱环节，且 OCR 精确转录尚未达到免人工水平——所以所有视觉读图结论一律**只作辅助证据**，关键数字必须人工二次核验，这是本工具的铁律，不因换模型而改变。

---

## 九、完整示例

```bash
# 默认：宿主智能体自带视觉（零配置）
paper-audit check --pdf ./paper.pdf --json audit.json --out report.md

# 第 2 层：叠加文本语义判断
paper-audit check --overleaf ./paper_src --llm-cmd 'python3 my_llm.py'

# 第 3 层：叠加视觉批量读图
paper-audit check --pdf ./paper.pdf --vlm-cmd 'python3 my_vlm.py {image}'

# 压基线真值对表（无需私有索引）
paper-audit check --pdf ./paper.pdf --source-papers ./baseline_pdfs
```
