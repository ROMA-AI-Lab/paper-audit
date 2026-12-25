#!/usr/bin/env bash
# paper-audit 一键审计脚本：三个档位，复制即用。
#
# 用法：
#   ./run_audit.sh fast <PDF路径>
#   ./run_audit.sh full <PDF路径> <LaTeX源码目录> <代码仓库目录>
#   ./run_audit.sh max  <PDF路径> <LaTeX源码目录> <代码仓库目录> <baseline源论文目录> [原始数据目录]
#
# 可选环境变量：
#   LLM_CMD   —— 文本语义判断命令，默认 'python3 <本目录>/my_llm.py'
#   VLM_CMD   —— 视觉读图命令，默认 'python3 <本目录>/my_vlm.py {image}'
#   PAPER_AUDIT_CONFIG —— 阈值配置路径，默认 ./paperaudit.yml（不存在则跳过）
#
# 依赖：已安装 paper-audit CLI；my_llm.py / my_vlm.py 已按需配置好 API key。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="${1:-}"
shift || true

LLM_CMD="${LLM_CMD:-python3 "$HERE/my_llm.py"}"
VLM_CMD="${VLM_CMD:-python3 "$HERE/my_vlm.py" {image}}"
CONFIG="${PAPER_AUDIT_CONFIG:-./paperaudit.yml}"

usage() {
  echo "用法: $0 {fast|full|max} ..." >&2
  echo "  fast <PDF>" >&2
  echo "  full <PDF> <LaTeX源码目录> <代码仓库目录>" >&2
  echo "  max  <PDF> <LaTeX源码目录> <代码仓库目录> <baseline源论文目录> [原始数据目录]" >&2
  exit 2
}

case "$MODE" in
  fast)
    PDF="${1:-}"; [ -n "$PDF" ] || usage
    exec paper-audit check --pdf "$PDF" --json audit.json --out report.md
    ;;
  full)
    PDF="${1:-}"; SRC="${2:-}"; CODE="${3:-}"
    [ -n "$PDF" ] && [ -n "$SRC" ] && [ -n "$CODE" ] || usage
    exec paper-audit check \
      --pdf "$PDF" --overleaf "$SRC" --github "$CODE" \
      --llm-cmd "$LLM_CMD" \
      --json audit.json --out report.md
    ;;
  max)
    PDF="${1:-}"; SRC="${2:-}"; CODE="${3:-}"; BASELINE="${4:-}"; RAW="${5:-}"
    [ -n "$PDF" ] && [ -n "$SRC" ] && [ -n "$CODE" ] && [ -n "$BASELINE" ] || usage
    CONFIG_ARG=()
    [ -f "$CONFIG" ] && CONFIG_ARG=(--config "$CONFIG")
    RAW_ARG=()
    [ -n "$RAW" ] && RAW_ARG=(--raw-data "$RAW")
    exec paper-audit check \
      --pdf "$PDF" --overleaf "$SRC" --github "$CODE" \
      --source-papers "$BASELINE" \
      --llm-cmd "$LLM_CMD" \
      --vlm-cmd "$VLM_CMD" \
      "${CONFIG_ARG[@]}" \
      "${RAW_ARG[@]}" \
      --json audit.json --out report.md
    ;;
  *)
    usage
    ;;
esac
