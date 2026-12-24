#!/usr/bin/env python3
"""paper-audit `--llm-cmd` 示例：接任意 OpenAI 兼容的文本大模型，判「正文↔表格」语义矛盾。

引擎协议（必须遵守）：
  - 判断提示词走 stdin（引擎把提示词从 stdin 送进来）；
  - 判断结果（矛盾 JSON 数组）打到 stdout（引擎读取 stdout 作为结果）。

用法：
  1) pip install openai
  2) 设环境变量（推荐）：
       export LLM_API_KEY=sk-xxxx
       export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1   # 阿里云百炼（默认）
       export LLM_MODEL=qwen-plus                                              # 或 qwen3.8-max / qwen-max
     其他兼容服务（DeepSeek / 硅基流动 / OpenAI / 自部署 vLLM 等）改 LLM_BASE_URL 即可。
  3) paper-audit check --overleaf ./paper_src --llm-cmd 'python3 examples/my_llm.py'

不想设环境变量时，可把下面 _DEFAULT_* 填上（不推荐把 key 写进代码）。
"""

import os
import sys

_DEFAULT_API_KEY = ""
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen-plus"


def main() -> int:
    api_key = os.environ.get("LLM_API_KEY", _DEFAULT_API_KEY).strip()
    if not api_key:
        print("错误: 未设置 LLM_API_KEY（或 my_llm.py 里的 _DEFAULT_API_KEY）", file=sys.stderr)
        return 2
    base_url = os.environ.get("LLM_BASE_URL", _DEFAULT_BASE_URL)
    model = os.environ.get("LLM_MODEL", _DEFAULT_MODEL)

    try:
        from openai import OpenAI
    except ImportError:
        print("错误: 需要 openai 库，请先 pip install openai", file=sys.stderr)
        return 2

    prompt = sys.stdin.read()
    if not prompt.strip():
        print("错误: stdin 为空（引擎未传入判断提示词）", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # 判定类任务用 0，尽量稳定可复现
        )
        out = resp.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        print(f"错误: 调用 LLM 失败: {e}", file=sys.stderr)
        return 3

    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
