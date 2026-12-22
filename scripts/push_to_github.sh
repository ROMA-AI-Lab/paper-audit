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
fi

git add .
if ! git diff --cached --quiet; then
  git commit -m "feat: release paper-audit v0.3.1 (PDF find_tables table forensics, pure-PDF 8-class numeric checks)"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin main
  echo "✅ 已推送更新至现有远程 origin"
elif command -v gh >/dev/null 2>&1; then
  gh repo create "${REPO_SLUG}" "${VISIBILITY}" --source=. --remote=origin --push
  echo "✅ 推送完成: https://github.com/${REPO_SLUG}"
else
  echo "请手动配置 remote origin 后推送。"
fi
