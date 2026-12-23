from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__
from .analyzers import (
    analyze_bib_files,
    analyze_corpus_pdfs,
    analyze_excel_files,
    analyze_latex_tables,
    analyze_pdf_tables,
    analyze_raster_images,
    analyze_repo,
    analyze_text_figure_consistency,
    analyze_vector_pdfs_and_tikz,
)
from .config import USER_CONFIG_PATH, load_project_config, load_user_config, save_user_config
from .eth_benchmark import run_eth_benchmark
from .fetchers import FetchError, fetch_github, fetch_overleaf, fetch_pdf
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
    if not args.pdf and not args.overleaf and not args.github:
        print("错误: 至少需要提供 --pdf、--overleaf 或 --github 之一。", file=sys.stderr)
        return 2

    workdir = (
        Path(args.workdir).expanduser().resolve()
        if args.workdir
        else Path(tempfile.mkdtemp(prefix="paper_audit_"))
    )
    workdir.mkdir(parents=True, exist_ok=True)
    summary = AuditSummary(
        pdf_source=args.pdf,
        overleaf_source=args.overleaf,
        github_source=args.github,
    )

    try:
        pdf_dir: Path | None = None
        ol_dir: Path | None = None
        gh_dir: Path | None = None
        cfg_dirs: list[Path] = []

        if args.pdf:
            pdf_dir = fetch_pdf(args.pdf, workdir / "pdf")
            cfg_dirs.append(pdf_dir)
        if args.overleaf:
            ol_dir = fetch_overleaf(args.overleaf, workdir / "paper")
            cfg_dirs.append(ol_dir)
        if args.github:
            gh_dir = fetch_github(args.github, workdir / "repo")
            cfg_dirs.append(gh_dir)

        explicit_cfg = Path(args.config).expanduser().resolve() if args.config else None
        proj_cfg = load_project_config(cfg_dirs, explicit_file=explicit_cfg)

        if pdf_dir:
            f_vec, pdf_cnt, c_cnt, s_cnt, b_cnt = analyze_vector_pdfs_and_tikz(pdf_dir, cfg=proj_cfg)
            f_pdf_tab, pdf_tab_cnt = analyze_pdf_tables(pdf_dir, cfg=proj_cfg)
            summary.pdf_files += pdf_cnt
            summary.vector_curves_extracted += c_cnt
            summary.scatter_groups_extracted += s_cnt
            summary.error_bands_extracted += b_cnt
            summary.pdf_tables_checked += pdf_tab_cnt
            summary.tables_checked += pdf_tab_cnt
            summary.findings.extend(f_vec + f_pdf_tab)

        if ol_dir:
            f_vec, pdf_cnt, c_cnt, s_cnt, b_cnt = analyze_vector_pdfs_and_tikz(ol_dir, cfg=proj_cfg)
            f_img, img_list = analyze_raster_images(ol_dir, cfg=proj_cfg)
            f_xls, xls_cnt = analyze_excel_files(ol_dir, cfg=proj_cfg)
            f_tab, tex_cnt, tab_cnt = analyze_latex_tables(ol_dir, cfg=proj_cfg)
            f_bib, bib_cnt = analyze_bib_files(ol_dir, offline=args.offline)
            f_tfc, tfc_cnt = analyze_text_figure_consistency(ol_dir, cfg=proj_cfg)

            summary.pdf_files += pdf_cnt
            summary.vector_curves_extracted += c_cnt
            summary.scatter_groups_extracted += s_cnt
            summary.error_bands_extracted += b_cnt
            summary.tex_files += tex_cnt
            summary.tables_checked += tab_cnt
            summary.bib_entries_checked += bib_cnt
            summary.excel_files += xls_cnt
            summary.image_files.extend([f"paper/{p}" for p in img_list])
            summary.findings.extend(f_vec + f_img + f_xls + f_tab + f_bib + f_tfc)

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


def cmd_corpus_scan(args: argparse.Namespace) -> int:
    pdf_dir = Path(args.dir).expanduser().resolve()
    if not pdf_dir.exists():
        print(f"错误: 目录不存在: {pdf_dir}", file=sys.stderr)
        return 2
    findings = analyze_corpus_pdfs(pdf_dir, threshold=args.threshold)
    lines = [
        f"# 🔍 跨论文 PDF 曲线复刻与兄弟投稿扫描报告 (`{pdf_dir}`)",
        "",
        f"- **命中异常论文对**: `{len(findings)}` 对（相关性阈值 `r >= {args.threshold}`）",
        "",
    ]
    for i, f in enumerate(findings, start=1):
        lines.append(f"{i}. **🔴 {f.title}**")
        lines.append(f"   - **证据**: {f.evidence}")
        lines.append(f"   - **建议**: {f.suggestion}")
    if not findings:
        lines.append("- 未检测到跨论文矢量曲线复制或缩放抄袭。")
    md = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


def cmd_benchmark_eth(args: argparse.Namespace) -> int:
    run_eth_benchmark(
        out_dir=Path(args.out_dir).expanduser().resolve(),
        zip_out=Path(args.zip).expanduser().resolve() if args.zip else None,
        report_md=Path(args.report).expanduser().resolve() if args.report else None,
        report_html=Path(args.html).expanduser().resolve() if args.html else None,
        report_json=Path(args.json).expanduser().resolve() if args.json else None,
        max_papers=args.max_papers,
        skip_download=args.skip_download,
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="paper-audit", description="CS 论文投稿前数据真实性与一致性自检工具"
    )
    parser.add_argument("--version", action="version", version=f"paper-audit {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="一次性引导配置 gh 与可选 Overleaf 凭据")
    p_init.set_defaults(func=cmd_init)

    p_chk = sub.add_parser("check", help="对 PDF / Overleaf 论文与 GitHub 仓库执行系统性体检")
    p_chk.add_argument("--pdf", help="单篇投稿 PDF 路径、OpenReview 链接或 arXiv 链接")
    p_chk.add_argument("--overleaf", help="Overleaf 链接、本地 .zip、.pdf 或源码目录")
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

    p_corp = sub.add_parser("corpus-scan", help="跨论文 PDF 语料库曲线复刻与兄弟投稿扫描")
    p_corp.add_argument("dir", help="包含多篇 PDF 的本地目录")
    p_corp.add_argument("--threshold", type=float, default=0.97, help="去趋势残差相关系数阈值")
    p_corp.add_argument("--out", help="输出 Markdown 报告路径")
    p_corp.set_defaults(func=cmd_corpus_scan)

    p_eth = sub.add_parser("benchmark-eth", help="一键下载 ETH ICLR 2027 实锤论文 PDF 并对比评测")
    p_eth.add_argument("--out-dir", default="./eth_iclr2027_pdfs", help="PDF 下载目录")
    p_eth.add_argument("--zip", help="将全部下载的 PDF 打包为指定 .zip 路径")
    p_eth.add_argument("--report", help="输出对比评测 Markdown 报告路径")
    p_eth.add_argument("--html", help="输出对比评测 HTML 报告路径")
    p_eth.add_argument("--json", help="输出结构化对比结果 JSON")
    p_eth.add_argument("--max-papers", type=int, help="可选：仅评测前 N 篇用于快速试跑")
    p_eth.add_argument("--skip-download", action="store_true", help="跳过下载，仅评测 --out-dir 中已有 PDF")
    p_eth.set_defaults(func=cmd_benchmark_eth)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
