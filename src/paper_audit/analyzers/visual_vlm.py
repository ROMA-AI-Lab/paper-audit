"""可插拔视觉大模型（VLM）读图复核钩子（进阶接口，默认关闭）。

设计定位（孙教授 2026-12-25 定方向）：
  - **主线是「宿主智能体自带视觉」**：WorkBuddy / Codex / Claude 等智能体本身就在跑
    视觉大模型，paper-audit 的 skill 直接指挥它们用自身视觉能力打开
    `visual_forensics/*.png` 读图，零配置、零 API key，任何老师都能用。
  - **本模块是给「爱折腾的老师」的进阶接口**：想全自动、可脚本化、批量跑、或接
    特定模型（Qwen 百炼 / GPT / Gemini / 自部署 Qwen-VL 等）时，用 `--vlm-cmd`
    注入一个外部命令，引擎对每张渲染出的位图表格页调用一次。

铁律（与 SKILL.md 一致）：
  - VLM 输出**只作为 INFO 级「辅助证据」**，绝不升降任何确定性告警；
  - 确定性取证（PRNG 指纹 / 像素差分 / 理想函数拟合 / 表格算术）才是硬证据；
  - 二者冲突时，以确定性证据为准，VLM 结论只供人工最终拍板时参考。

协议（与 `--llm-cmd` 的「prompt 走 stdin」保持一致）：
  - 命令模板支持占位符 `{image}`，运行时替换为 PNG 的绝对路径；
  - 审图提示词（prompt）走 stdin；
  - stdout 返回 JSON 或自由文本，引擎原样记录，不强约束结构。
"""

from __future__ import annotations

from pathlib import Path

from ..models import Finding, Severity

# 引擎固定生成的审图提示词：让 VLM 聚焦「读表 + 转结构化 + 找可疑」，而非泛泛看图
_REVIEW_PROMPT = (
    "你是学术论文数据真实性复核助手。请仔细查看这张论文页面渲染图，"
    "并严格按以下格式用 JSON 回答（不要输出 JSON 以外的内容）：\n"
    '{"has_table": true/false, "readable": true/false, '
    '"rows": [{"method": "方法名", "metrics": {"指标名": 数值, ...}}, ...], '
    '"anomalies": ["可疑点1", "可疑点2"], "notes": "一句话总结"}\n\n'
    "要求：\n"
    "1. has_table：图内是否存在结果对比表；\n"
    "2. readable：表格数字是否清晰可读（模糊/遮挡/涂改记为 false）；\n"
    "3. rows：若可读，逐行转录「方法名 + 各指标数值」，数字务必精确照抄；\n"
    "4. anomalies：任何可疑之处（数字涂改/PS 痕迹/异常对齐/明显不合理数值/与常见基线量级不符）。"
)


def build_vlm_caller(cmd: str):
    """用外部命令构造可插拔 VLM 读图器。

    协议：命令模板里的 ``{image}`` 替换为图片绝对路径；审图提示词走 stdin；
    stdout 返回结果文本。示例：

        --vlm-cmd 'python3 ~/qwen_vlm.py {image}'

    其中 ``qwen_vlm.py`` 从 ``sys.argv[1]`` 读图片路径、从 stdin 读 prompt，
    把模型回答打到 stdout。与 ``--llm-cmd``（prompt 走 stdin）保持同一风格。
    """
    import subprocess

    def _call(image_path: str, prompt: str) -> str:
        resolved = cmd.replace("{image}", image_path)
        proc = subprocess.run(
            resolved, shell=True, input=prompt, text=True, capture_output=True, timeout=300
        )
        if proc.returncode != 0:
            raise RuntimeError(f"VLM 命令退出码 {proc.returncode}: {proc.stderr[:300]}")
        return proc.stdout

    return _call


def run_vlm_review(
    png_rel_paths: list[str],
    workspace: Path,
    vlm_caller,
    prompt: str | None = None,
    max_images: int = 60,
) -> list[dict]:
    """对每张渲染出的位图表格页调用 VLM 读图，返回复核记录。

    返回 list[dict]，每条：
      {"png": 相对路径, "output": VLM 原文, "error": 错误信息(可选)}

    - 单张失败只记 error，不影响其余图片；
    - 结果由调用方落盘 ``vlm_review.json`` 并汇总为一条 INFO finding。
    """
    prompt = prompt or _REVIEW_PROMPT
    reviews: list[dict] = []
    for rel in png_rel_paths[:max_images]:
        abs_path = workspace / rel
        if not abs_path.exists():
            reviews.append({"png": rel, "error": "文件不存在"})
            continue
        try:
            out = vlm_caller(str(abs_path), prompt)
            reviews.append({"png": rel, "output": out})
        except Exception as e:  # noqa: BLE001
            reviews.append({"png": rel, "error": str(e)})
    return reviews


def summarize_vlm_review(reviews: list[dict]) -> Finding | None:
    """把 VLM 复核记录汇总为一条 INFO 辅助证据 finding（不升降确定性告警）。"""
    if not reviews:
        return None
    ok = sum(1 for r in reviews if "output" in r and not r.get("error"))
    failed = len(reviews) - ok
    return Finding(
        category="vlm_review",
        severity=Severity.INFO,
        title=f"视觉大模型复核完成（辅助证据，{ok} 张成功 / {failed} 张失败）",
        location="visual_vlm",
        evidence=(
            "已对视觉兜底渲染出的位图表格页调用 VLM 读图（结果见 vlm_review.json）。"
            "该结论为**辅助证据**：不升降任何确定性告警；与确定性取证冲突时以确定性证据为准，"
            "关键数字仍须人工二次核验。"
        ),
        suggestion="结合 vlm_review.json 与确定性告警逐页人工复核。",
        extra={"reviews": reviews},
    )
