#!/usr/bin/env python3
"""paper-audit `--vlm-cmd` 示例：接任意 OpenAI 兼容的视觉大模型，读位图表格页。

引擎协议（必须遵守）：
  - 命令行里的 `{image}` 占位符被引擎替换为 PNG 绝对路径（作为第 1 个参数传入）；
  - 审图提示词走 stdin（引擎把提示词从 stdin 送进来）；
  - 读表结果（JSON）打到 stdout（引擎读取 stdout 作为结果）。

用法：
  1) pip install openai
  2) 设环境变量（推荐）：
       export VLM_API_KEY=sk-xxxx
       export VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1   # 阿里云百炼（默认）
       export VLM_MODEL=qwen-vl-max                                            # 或 qwen-vl-plus / 自部署 Qwen3-VL
     其他兼容服务（DeepSeek-VL / 硅基流动 / OpenAI / 自部署 vLLM 等）改 VLM_BASE_URL 即可。
  3) paper-audit check --pdf ./paper.pdf --vlm-cmd 'python3 examples/my_vlm.py {image}'

结果只作 INFO 级「辅助证据」，绝不升降任何确定性告警；关键数字仍须人工二次核验。
"""

import base64
import os
import sys

_DEFAULT_API_KEY = ""
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen-vl-max"


def main() -> int:
    if len(sys.argv) < 2:
        print("错误: 需要图片路径参数（引擎会把 {image} 替换为 PNG 绝对路径）", file=sys.stderr)
        return 2
    img = sys.argv[1]

    api_key = os.environ.get("VLM_API_KEY", _DEFAULT_API_KEY).strip()
    if not api_key:
        print("错误: 未设置 VLM_API_KEY（或 my_vlm.py 里的 _DEFAULT_API_KEY）", file=sys.stderr)
        return 2
    base_url = os.environ.get("VLM_BASE_URL", _DEFAULT_BASE_URL)
    model = os.environ.get("VLM_MODEL", _DEFAULT_MODEL)

    try:
        from openai import OpenAI
    except ImportError:
        print("错误: 需要 openai 库，请先 pip install openai", file=sys.stderr)
        return 2

    prompt = sys.stdin.read()
    try:
        with open(img, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        print(f"错误: 图片不存在: {img}", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0.0,
        )
        out = resp.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        print(f"错误: 调用 VLM 失败: {e}", file=sys.stderr)
        return 3

    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
