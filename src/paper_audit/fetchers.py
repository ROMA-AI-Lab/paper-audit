from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import httpx

from .config import load_user_config


class FetchError(RuntimeError):
    """Raised when Overleaf or GitHub workspace cannot be fetched automatically."""


def _extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise FetchError(f"Unsafe path in zip archive: {member.filename}")
        zf.extractall(dest)
    return dest


def fetch_github(source: str, dest: Path) -> Path:
    """拉取 GitHub 公开/私有仓库，或直接复用本地代码目录 / zip。"""
    local_path = Path(source).expanduser()
    if local_path.exists():
        if local_path.is_dir():
            return local_path.resolve()
        if local_path.suffix.lower() == ".zip":
            return _extract_zip(local_path, dest)

    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("gh"):
        cmd = ["gh", "repo", "clone", source, str(dest), "--", "--depth", "1"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return dest

    if shutil.which("git"):
        cmd = ["git", "clone", "--depth", "1", source, str(dest)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return dest
        raise FetchError(
            f"无法拉取 GitHub 仓库 ({source})。\n"
            f"若为私有仓库，请先执行一次 `gh auth login` 或配置 SSH Key。\n"
            f"详情: {res.stderr.strip()}"
        )

    raise FetchError("本机未检测到 `gh` 或 `git` 命令，请先安装。")


def _parse_overleaf_url(url: str) -> tuple[str | None, str | None]:
    m_proj = re.search(r"overleaf\.com/project/([a-fA-F0-9]+)", url)
    if m_proj:
        return "project", m_proj.group(1)
    m_read = re.search(r"overleaf\.com/read/([a-zA-Z0-9#_-]+)", url)
    if m_read:
        return "read", m_read.group(1)
    return None, None


def fetch_overleaf(source: str, dest: Path, cookie: str | None = None) -> Path:
    """
    拉取 Overleaf 项目源码（含 .tex、.bib、矢量 PDF 和原始 PNG 图）：
    1. 本地 .zip 或目录直接加载
    2. Overleaf /project/<id> 优先通过 Session Cookie 下载 zip，其次尝试 Overleaf Git
    3. Overleaf /read/<token> 尝试通过页面获取项目 zip
    """
    local_path = Path(source).expanduser()
    if local_path.exists():
        if local_path.is_dir():
            return local_path.resolve()
        if local_path.suffix.lower() == ".zip":
            return _extract_zip(local_path, dest)

    cfg = load_user_config()
    ol_cookie = (
        cookie
        or os.environ.get("OVERLEAF_SESSION_COOKIE")
        or cfg.get("overleaf_cookie")
    )
    ol_git_token = os.environ.get("OVERLEAF_GIT_TOKEN") or cfg.get("overleaf_git_token")

    kind, ident = _parse_overleaf_url(source)
    if not kind or not ident:
        raise FetchError(
            f"无法识别 Overleaf 来源: {source}。请提供 Overleaf 链接、本地 .zip 或源码目录。"
        )

    headers = {"User-Agent": "Mozilla/5.0 (compatible; paper-audit/0.1)"}
    if ol_cookie:
        headers["Cookie"] = (
            ol_cookie if "=" in ol_cookie else f"overleaf_session2={ol_cookie}"
        )

    zip_file = dest.parent / "overleaf_source.zip"
    dest.mkdir(parents=True, exist_ok=True)

    # 策略 A: 通过 Overleaf Project Download ZIP 接口直接拉取
    if kind == "project" and ol_cookie:
        dl_url = f"https://www.overleaf.com/project/{ident}/download/zip"
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(dl_url, headers=headers)
            if resp.status_code == 200 and resp.content[:2] == b"PK":
                zip_file.write_bytes(resp.content)
                return _extract_zip(zip_file, dest)

    # 策略 B: 通过 Overleaf Git 协议拉取
    if kind == "project" and shutil.which("git"):
        git_url = (
            f"https://git:{ol_git_token}@git.overleaf.com/{ident}"
            if ol_git_token
            else f"https://git.overleaf.com/{ident}"
        )
        res = subprocess.run(
            ["git", "clone", "--depth", "1", git_url, str(dest)],
            capture_output=True,
            text=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        if res.returncode == 0:
            return dest

    # 策略 C: 尝试从 Read-only 分享链接拉取
    if kind == "read":
        with httpx.Client(follow_redirects=True, timeout=45.0) as client:
            resp = client.get(source, headers=headers)
            m_pid = re.search(r'"project_id"\s*:\s*"([a-fA-F0-9]{24})"', resp.text)
            if m_pid:
                pid = m_pid.group(1)
                dl_url = f"https://www.overleaf.com/project/{pid}/download/zip"
                z_resp = client.get(dl_url, headers=headers)
                if z_resp.status_code == 200 and z_resp.content[:2] == b"PK":
                    zip_file.write_bytes(z_resp.content)
                    return _extract_zip(zip_file, dest)

    raise FetchError(
        "Overleaf 自动下载受鉴权/防爬限制。请任选以下方式之一：\n"
        "1) 一次性运行 `paper-audit init` 配置您的 Overleaf Session Cookie 或 Git Token；\n"
        "2) 直接在 Overleaf 点击 Menu -> Download -> Source (.zip)，并将本地 zip 路径传给 `--overleaf`。"
    )
