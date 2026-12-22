#!/usr/bin/env bash
set -euo pipefail

REPO_SLUG="${1:-roma-ai-lab/paper-audit}"
VISIBILITY="${2:---public}"

if ! command -v git >/dev/null 2>&1; then
  echo "错误: 未安装 git"
  exit 1
fi

if [ ! -d ".git" ]; then
  git init -b main
  git add .
  git commit -m "feat: initial release of paper-audit (CS-aware integrity auditor & Agent Skill)"
fi

if command -v gh >/dev/null 2>&1; then
  echo "正在使用 GitHub CLI 创建并推送仓库: ${REPO_SLUG} (${VISIBILITY})..."
  gh repo create "${REPO_SLUG}" "${VISIBILITY}" --source=. --remote=origin --push
  echo "✅ 推送完成: https://github.com/${REPO_SLUG}"
else
  echo "未检测到 gh CLI。请先在 GitHub 网页手动创建仓库 ${REPO_SLUG}，然后执行："
  echo "  git remote add origin https://github.com/${REPO_SLUG}.git"
  echo "  git push -u origin main"
fi
