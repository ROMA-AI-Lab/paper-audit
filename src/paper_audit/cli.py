from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from .analyzers import (
    analyze_bib_files,
    analyze_excel_files,
    analyze_latex_tables,
    analyze_raster_images,
    analyze_repo,
    analyze_vector_pdfs_and_tikz,
)
from .config import USER_CONFIG_PATH, load_project_config, load_user_config, save_user_config
from .fetchers import FetchError, fetch_github, fetch_overleaf
from .models import AuditSummary
from .report import render_html, render_markdown


def cmd_init(_args: argparse.Namespace) -> int:
    print("=== paper-audit 初始化向导 ===")
    gh_ok = shutil.which("gh") is not None
    git_ok = shutil.which("git") is not None
    print(f"- git: {'OK' if git_ok else '未安装'}")
    print(f"- gh (GitHub CLI，用于无感拉取私有库): {'OK' if gh_ok else '未安装，建议 brew install gh && gh auth login'}")

    cfg = load_user_config()
    print("\n[可选] 配置 Overleaf 鉴权（直接回车跳过，跳过仍可通过本地 .zip 兜底）:")
    cookie = input("Overleaf Session Cookie (overleaf_session2 值): ").strip()
    if cookie:
        cfg["overleaf_cookie"] = cookie
    token = input("Overleaf Git Token (若使用 Overleaf Git 同步): ").strip()
    if token:
        cfg["overleaf_git_token"] = token

    save_user_config(cfg)
    print(f"\n配置已保存至 {USER_CONFIG_PATH}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    if not args.overleaf and not args.github:
        print("错误: 至少需要提供 --overleaf 或 --github 之一。", file=sys.stderr)
        return 2

    workdir = (
        Path(args.workdir).expanduser().resolve()
        if args.workdir
        else Path(tempfile.mkdtemp(prefix="paper_audit_"))
    )
    workdir.mkdir(parents=True, exist_ok=True)
    summary = AuditSummary(overleaf_source=args.overleaf, github_source=args.github)

    try:
        ol_dir: Path | None = None
        gh_dir: Path | None = None
        cfg_dirs: list[Path] = []

        if args.overleaf:
            ol_dir = fetch_overleaf(args.overleaf, workdir / "paper")
            cfg_dirs.append(ol_dir)
        if args.github:
            gh_dir = fetch_github(args.github, workdir / "repo")
            cfg_dirs.append(gh_dir)

        explicit_cfg = Path(args.config).expanduser().resolve() if args.config else None
        proj_cfg = load_project_config(cfg_dirs, explicit_file=explicit_cfg)

        if ol_dir:
            f_vec, pdf_cnt = analyze_vector_pdfs_and_tikz(ol_dir, cfg=proj_cfg)
            f_img, img_list = analyze_raster_images(ol_dir, cfg=proj_cfg)
            f_xls, xls_cnt = analyze_excel_files(ol_dir, cfg=proj_cfg)
            f_tab, tex_cnt, tab_cnt = analyze_latex_tables(ol_dir, cfg=proj_cfg)
            f_bib, bib_cnt = analyze_bib_files(ol_dir, offline=args.offline)

            summary.pdf_files += pdf_cnt
            summary.tex_files += tex_cnt
            summary.tables_checked += tab_cnt
            summary.bib_entries_checked += bib_cnt
            summary.excel_files += xls_cnt
            summary.image_files.extend([f"paper/{p}" for p in img_list])
            summary.findings.extend(f_vec + f_img + f_xls + f_tab + f_bib)

        if gh_dir:
            f_repo, py_cnt, nb_digests, key_files = analyze_repo(gh_dir, cfg=proj_cfg)
            f_repo_xls, repo_xls_cnt = analyze_excel_files(gh_dir, cfg=proj_cfg)
            f_repo_img, repo_imgs = analyze_raster_images(gh_dir, cfg=proj_cfg)

            summary.py_files_checked += py_cnt
            summary.excel_files += repo_xls_cnt
            summary.ipynb_digests.extend(nb_digests)
            summary.repo_key_files.extend(key_files)
            summary.image_files.extend([f"repo/{p}" for p in repo_imgs])
            summary.findings.extend(f_repo + f_repo_xls + f_repo_img)

        md = render_markdown(summary, role=args.role)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        else:
            print(md)

        if args.html:
            Path(args.html).write_text(render_html(summary, role=args.role), encoding="utf-8")

        if args.json:
            payload = summary.to_dict()
            payload["workspace_dir"] = str(workdir)
            Path(args.json).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        return 0
    except FetchError as e:
        print(f"[拉取失败] {e}", file=sys.stderr)
        return 3
    finally:
        if not args.keep_temp and not args.workdir:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="paper-audit", description="CS 论文投稿前数据真实性与一致性自检工具"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="一次性引导配置 gh 与可选 Overleaf 凭据")
    p_init.set_defaults(func=cmd_init)

    p_chk = sub.add_parser("check", help="对 Overleaf 论文与 GitHub 仓库执行系统性体检")
    p_chk.add_argument("--overleaf", help="Overleaf 链接、本地 .zip 或源码目录")
    p_chk.add_argument("--github", help="GitHub 仓库 URL 或本地代码目录")
    p_chk.add_argument("--role", choices=["advisor", "student"], default="advisor", help="报告视角")
    p_chk.add_argument("--config", help="指定 .paperaudit.yml 白名单配置文件")
    p_chk.add_argument("--out", help="输出 Markdown 报告路径")
    p_chk.add_argument("--html", help="输出可打印单文件 HTML 报告路径")
    p_chk.add_argument("--json", help="输出结构化 JSON 供 Agent 深挖")
    p_chk.add_argument("--workdir", help="指定持久化临时目录（供 Agent 继续读取 PNG 和代码）")
    p_chk.add_argument("--keep-temp", action="store_true", help="检查后保留临时目录")
    p_chk.add_argument("--offline", action="store_true", help="离线模式（跳过联网核验 .bib）")
    p_chk.set_defaults(func=cmd_check)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
