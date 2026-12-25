from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from . import __version__
from .analyzers import (
    analyze_bib_files,
    analyze_corpus_pdfs,
    analyze_excel_files,
    analyze_latex_tables,
    analyze_pdf_references,
    analyze_pdf_tables,
    analyze_raster_images,
    analyze_repo,
    analyze_statistical_feasibility,
    analyze_text_figure_consistency,
    analyze_vector_pdfs_and_tikz,
    build_llm_caller,
    build_vlm_caller,
    collect_paper_curves,
    compare_against_source_papers,
    compare_curves,
    detect_truth_discrepancy,
    extract_baselines_from_tex,
    extract_tables_from_pdf_dir,
    fetch_truth_for_baseline,
    load_repro_curves,
    reconstruct_bitmap_curves,
    render_bitmap_table_pages,
    run_vlm_review,
    suggest_source_papers,
    summarize_vlm_review,
)
from .config import DEFAULT_THRESHOLDS, USER_CONFIG_PATH, load_project_config, load_user_config, save_user_config
from .eth_benchmark import run_eth_benchmark
from .fetchers import FetchError, fetch_github, fetch_overleaf, fetch_pdf
from .models import AuditSummary, Finding, Severity
from .report import ICON, render_html, render_markdown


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


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _fingerprint(sources: list[tuple[str, object]], cfg) -> dict:
    inputs: dict[str, dict] = {}
    for label, src in sources:
        if isinstance(src, Path) and src.is_file():
            digest, size = _sha256_file(src)
            inputs[label] = {"sha256": digest, "size": size}
        else:
            inputs[label] = {"value": str(src), "sha256": None, "size": None}
    return {
        "engine_version": __version__,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": inputs,
        "thresholds": {**DEFAULT_THRESHOLDS, **cfg.thresholds},
    }


def _extract_pdf_images(pdf_dir: Path, out_dir: Path) -> int:
    """把 PDF 内嵌位图落盘，供栅格元数据/哈希重复检测复用。"""
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for pdf_path in sorted(pdf_dir.rglob("*.pdf")):
        try:
            doc = pymupdf.open(pdf_path)
        except Exception:
            continue
        with doc:
            for pno, page in enumerate(doc, start=1):
                for im in page.get_images(full=True):
                    xref = im[0]
                    try:
                        info = doc.extract_image(xref)
                    except Exception:
                        continue
                    target = out_dir / f"{pdf_path.stem}_p{pno:02d}_x{xref}.{info['ext']}"
                    if not target.exists():
                        target.write_bytes(info["image"])
                        count += 1
    return count


def _safe_cleanup(path: Path) -> bool:
    """优先使用系统回收站（不硬删），失败则保留并提示用户自行清理。"""
    p = str(path)
    candidates = [
        ("/usr/bin/trash", [p]),
        ("trash-put", [p]),
        ("gio", ["trash", p]),
        # 路径经 argv 传入 AppleScript，避免字符串插值被引号/反斜杠破坏
        (
            "osascript",
            ["-e", "on run argv",
             "-e", 'tell application "Finder" to delete (POSIX file (item 1 of argv))',
             "-e", "end run", p],
        ),
    ]
    for cmd, args in candidates:
        if shutil.which(cmd) or Path(cmd).exists():
            try:
                r = subprocess.run([cmd, *args], capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    return True
            except Exception:
                continue
    return False


def _assign_uids(findings: list) -> None:
    """给所有 finding 赋全局稳定编号（#1..#N），报告与 review 共用同一编号。"""
    for i, f in enumerate(findings, start=1):
        f.uid = f"#{i}"


def _apply_review(findings: list, review_path: Path | None) -> int:
    """回填人工/Agent 复核结论（检出→复核→降级证据链）。

    匹配优先级：uid（全局稳定编号，推荐）→ index（全局 1-based，兼容旧写法）
    → match（标题/位置/证据子串）→ category+match。uid 与报告里每条显示的
    `[#n]` 一致，避免按 HIGH/MEDIUM 分组重排后 index 错位打错 finding。
    """
    if not review_path:
        return 0
    data = json.loads(review_path.read_text(encoding="utf-8"))
    rules = data if isinstance(data, list) else data.get("rules", [])
    applied = 0
    for rule in rules:
        status = rule.get("status", "downgraded")
        evidence = rule.get("evidence", "")
        uid = str(rule.get("uid") or "").strip()
        idx = rule.get("index")
        match = str(rule.get("match") or "")
        cat = rule.get("category")
        for i, f in enumerate(findings, start=1):
            hit = False
            if uid and f.uid == uid:
                hit = True
            elif idx is not None and int(idx) == i:
                hit = True
            elif match and match in (f.title + " " + f.location + " " + f.evidence):
                hit = True
            elif cat and f.category == cat and (not match or match in f.location):
                hit = True
            if hit:
                f.review_status = status
                f.review_evidence = evidence
                applied += 1
    return applied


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
        evidence_dir=str(workdir),
    )

    try:
        pdf_dir: Path | None = None
        ol_dir: Path | None = None
        gh_dir: Path | None = None
        cfg_dirs: list[Path] = []
        sources: list[tuple[str, object]] = []

        if args.pdf:
            pdf_dir = fetch_pdf(args.pdf, workdir / "pdf")
            cfg_dirs.append(pdf_dir)
            sources.append(("pdf", args.pdf))
        if args.overleaf:
            ol_dir = fetch_overleaf(args.overleaf, workdir / "paper")
            cfg_dirs.append(ol_dir)
            sources.append(("overleaf", args.overleaf))
        if args.github:
            gh_dir = fetch_github(args.github, workdir / "repo")
            cfg_dirs.append(gh_dir)
            sources.append(("github", args.github))

        explicit_cfg = Path(args.config).expanduser().resolve() if args.config else None
        proj_cfg = load_project_config(cfg_dirs, explicit_file=explicit_cfg)
        summary.fingerprint = _fingerprint(sources, proj_cfg)
        max_check = int(args.max_bib_check)
        llm_caller = build_llm_caller(args.llm_cmd) if args.llm_cmd else None
        vlm_caller = build_vlm_caller(args.vlm_cmd) if args.vlm_cmd else None
        main_tables: list = []

        if pdf_dir:
            f_vec, pdf_cnt, c_cnt, s_cnt, b_cnt = analyze_vector_pdfs_and_tikz(pdf_dir, cfg=proj_cfg)
            f_pdf_tab, pdf_tab_cnt = analyze_pdf_tables(pdf_dir, cfg=proj_cfg)
            f_ref, ref_cnt = analyze_pdf_references(pdf_dir, offline=args.offline, max_check=max_check, cfg=proj_cfg)
            f_stat = analyze_statistical_feasibility(pdf_dir)
            img_dir = workdir / "extracted_pdf_images"
            extracted = _extract_pdf_images(pdf_dir, img_dir)
            # PDF 内嵌位图重复由 pdf_bitmap（含逐像素差分）负责，这里只查软件元数据，避免叠加误报
            f_raster, img_list = analyze_raster_images(img_dir, cfg=proj_cfg, check_duplicates=False)
            # 位图曲线重建桥：纯 PDF 无矢量基元时，从内嵌位图重建数据点 + 形状取证
            f_curve, curves_json, curve_cnt = reconstruct_bitmap_curves(pdf_dir, cfg=proj_cfg)
            if curves_json:
                (workdir / "bitmap_curves.json").write_text(
                    json.dumps(curves_json, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            # 纯位图表格视觉兜底：渲染 find_tables 读不出的表格页为 PNG，供人工/视觉大模型核对
            f_vtf, vtf_pngs, vtf_cnt = render_bitmap_table_pages(
                pdf_dir, workdir / "visual_forensics", cfg=proj_cfg
            )
            summary.visual_forensics.extend(vtf_pngs)
            summary.findings.extend(f_vtf)
            # 进阶接口：注入 --vlm-cmd 时，对每张渲染出的位图表格页调用外部 VLM 读图
            if vlm_caller and vtf_pngs:
                reviews = run_vlm_review(vtf_pngs, workdir, vlm_caller)
                summary.vlm_reviews = reviews
                (workdir / "vlm_review.json").write_text(
                    json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                f_vlm = summarize_vlm_review(reviews)
                if f_vlm:
                    summary.findings.append(f_vlm)
                summary.mark("vlm_review", "ran",
                             f"对 {len(reviews)} 张位图表格页调用外部 VLM 读图（辅助证据，见 vlm_review.json）",
                             count=len(reviews))
            elif vtf_pngs:
                summary.mark("vlm_review", "skipped",
                             "未注入 --vlm-cmd；默认由宿主智能体自带视觉读 visual_forensics/*.png（零配置）")
            # 收集 PDF 结果表，供「源论文对表」识别 baseline
            main_tables.extend(extract_tables_from_pdf_dir(pdf_dir, proj_cfg))
            summary.pdf_files += pdf_cnt
            summary.vector_curves_extracted += c_cnt
            summary.scatter_groups_extracted += s_cnt
            summary.error_bands_extracted += b_cnt
            summary.bitmap_curves_reconstructed += curve_cnt
            summary.pdf_tables_checked += pdf_tab_cnt
            summary.tables_checked += pdf_tab_cnt
            summary.bib_entries_checked += ref_cnt
            summary.image_files.extend([f"extracted_pdf_images/{p}" for p in img_list])
            summary.findings.extend(f_vec + f_pdf_tab + f_ref + f_stat + f_raster + f_curve)
            summary.mark("vector_and_bitmap_forensics", "ran", count=c_cnt + s_cnt + b_cnt)
            summary.mark("bitmap_curve_reconstruction", "ran",
                         f"从内嵌位图重建 {curve_cnt} 条曲线（归一化点序列落盘 bitmap_curves.json，供正文↔图核对）",
                         count=curve_cnt)
            summary.mark("pdf_tables", "ran", count=pdf_tab_cnt)
            summary.mark("visual_table_fallback", "ran",
                         f"渲染 {vtf_cnt} 个疑似位图表格页为 PNG（visual_forensics/，供人工/视觉大模型核对）",
                         count=vtf_cnt)
            summary.mark("pdf_references", "skipped" if args.offline else "ran",
                         "离线模式跳过联网核验" if args.offline else "PDF 参考文献四元组核验", count=ref_cnt)
            stat_note = "p 值理论下限/非法值核验"
            if not f_stat and pdf_tab_cnt == 0:
                stat_note = "文本中未提取到 p 值（表格可能为位图，须按清单⑤视觉/手工复算）"
            summary.mark("statistical_feasibility", "ran", stat_note, count=len(f_stat))
            summary.mark("raster_images", "ran", f"从 PDF 提取内嵌位图 {extracted} 张（仅元数据，重复检测已由 pdf_bitmap 覆盖）",
                         count=len(img_list))

        if ol_dir:
            f_vec, pdf_cnt, c_cnt, s_cnt, b_cnt = analyze_vector_pdfs_and_tikz(ol_dir, cfg=proj_cfg)
            f_img, img_list = analyze_raster_images(ol_dir, cfg=proj_cfg)
            f_xls, xls_cnt = analyze_excel_files(ol_dir, cfg=proj_cfg)
            f_tab, tex_cnt, tab_cnt = analyze_latex_tables(ol_dir, cfg=proj_cfg)
            f_bib, bib_cnt = analyze_bib_files(ol_dir, offline=args.offline, max_check=max_check, cfg=proj_cfg)
            # 收集 ParsedTable 供事实卡与基线真值对表
            parsed_tables: list = []
            from .analyzers.table_forensics import _parse_latex_tables_from_text
            for tex_path in sorted(ol_dir.rglob("*.tex")):
                rel = str(tex_path.relative_to(ol_dir))
                parsed_tables.extend(
                    _parse_latex_tables_from_text(rel, tex_path.read_text(encoding="utf-8", errors="ignore"))
                )
            main_tables.extend(parsed_tables)
            f_tfc, tfc_cnt = analyze_text_figure_consistency(
                ol_dir, cfg=proj_cfg, llm_caller=llm_caller, parsed_tables=parsed_tables
            )
            f_ref, ref_cnt = analyze_pdf_references(ol_dir, offline=args.offline, max_check=max_check, cfg=proj_cfg)
            f_stat = analyze_statistical_feasibility(ol_dir)

            summary.pdf_files += pdf_cnt
            summary.vector_curves_extracted += c_cnt
            summary.scatter_groups_extracted += s_cnt
            summary.error_bands_extracted += b_cnt
            summary.tex_files += tex_cnt
            summary.tables_checked += tab_cnt
            summary.bib_entries_checked += bib_cnt + ref_cnt
            summary.excel_files += xls_cnt
            summary.image_files.extend([f"paper/{p}" for p in img_list])
            summary.findings.extend(f_vec + f_img + f_xls + f_tab + f_bib + f_tfc + f_ref + f_stat)
            summary.mark("vector_and_bitmap_forensics", "ran", count=c_cnt + s_cnt + b_cnt)
            summary.mark("latex_tables", "ran", count=tab_cnt)
            summary.mark("bib_verifier", "skipped" if args.offline else "ran",
                         "离线模式跳过联网核验" if args.offline else "四元组核验", count=bib_cnt)
            summary.mark("pdf_references", "skipped" if args.offline else "ran",
                         "离线模式跳过联网核验" if args.offline else "PDF 参考文献四元组核验", count=ref_cnt)
            summary.mark("text_figure_consistency", "ran",
                         "LLM 语义判断已启用" if llm_caller else "离线事实卡模式（未注入 --llm-cmd，不判语义矛盾）",
                         count=tfc_cnt)
            summary.mark("statistical_feasibility", "ran", "p 值理论下限/非法值核验", count=len(f_stat))
            summary.mark("raster_images", "ran", count=len(img_list))
            summary.mark("excel_files", "ran", count=xls_cnt)

            # 本地真值索引对表（零网络）
            f_truth = detect_truth_discrepancy(parsed_tables)
            summary.findings.extend(f_truth)
            summary.mark("truth_fetcher_local", "ran", "本地基线真值索引对表", count=len(f_truth))

            # 按需联网溯源（显式开启，防反爬与慢请求）
            if args.fetch_truth:
                tex_all = "\n".join(
                    p.read_text(encoding="utf-8", errors="ignore") for p in sorted(ol_dir.rglob("*.tex"))
                )
                baselines = extract_baselines_from_tex(tex_all)[: args.max_truth]
                located = 0
                for m in baselines:
                    try:
                        hit = fetch_truth_for_baseline(m)
                        if hit.found:
                            located += 1
                    except Exception:
                        continue
                summary.mark("truth_fetcher_online", "ran", f"联网溯源 {len(baselines)} 个基线，定位 {located} 个",
                             count=located)
            else:
                summary.mark("truth_fetcher_online", "skipped", "需 --fetch-truth 开启联网基线溯源")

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
            summary.mark("repo_ast", "ran", count=py_cnt)
            summary.mark("repo_excel", "ran", count=repo_xls_cnt)
            summary.mark("repo_raster", "ran", count=len(repo_imgs))

        if not ol_dir:
            summary.mark("text_figure_consistency", "skipped", "需提供 --overleaf 源码以抽取正文事实卡")
            summary.mark("truth_fetcher_local", "skipped", "需提供 --overleaf 源码以解析 LaTeX 表格")
            summary.mark("truth_fetcher_online", "skipped", "需提供 --overleaf 源码与 --fetch-truth")

        # ── 源论文真值对表（通用：主论文 baseline 数值 vs 用户提供的源论文） ──
        if main_tables:
            f_suggest = suggest_source_papers(main_tables)
            if f_suggest:
                summary.findings.append(f_suggest)
            if args.source_papers:
                f_sp, missing, cmp_cnt = compare_against_source_papers(
                    main_tables, args.source_papers, cfg=proj_cfg
                )
                summary.findings.extend(f_sp)
                if missing:
                    summary.findings.append(
                        Finding(
                            category="truth_discrepancy",
                            severity=Severity.INFO,
                            title=f"{len(missing)} 个 baseline 未在源论文目录匹配到真值",
                            location="source_paper_truth",
                            evidence=(
                                f"以下 baseline 未能在 --source-papers 目录的表格中匹配到数值行，"
                                f"无法对表：{', '.join(sorted(missing)[:30])}"
                                f"{'…' if len(missing) > 30 else ''}。"
                            ),
                            suggestion="补齐这些 baseline 的源论文 PDF 后重新运行，或人工录入其真值。",
                            extra={"missing_baselines": sorted(missing)},
                        )
                    )
                summary.mark("source_paper_truth", "ran",
                             f"对 {cmp_cnt} 个 baseline 做源论文真值对表，{len(missing)} 个未匹配",
                             count=cmp_cnt)
            else:
                summary.mark("source_paper_truth", "skipped",
                             "需 --source-papers <dir> 提供 baseline 源论文 PDF 以做压基线对表")
        else:
            summary.mark("source_paper_truth", "skipped", "未解析到结果表，无法识别 baseline")

        # ── 原始数据 + 绘图脚本复现对表（最后一层取证：把「疑似占位曲线」升级为「重跑复现实锤」） ──
        if args.raw_data:
            raw_dir = Path(args.raw_data).expanduser().resolve()
            repro_curves, f_load, repro_stats = load_repro_curves(raw_dir, workdir, cfg=proj_cfg)
            summary.findings.extend(f_load)
            if repro_curves:
                paper_curves = collect_paper_curves([pdf_dir, ol_dir], cfg=proj_cfg)
                f_cmp, comparisons = compare_curves(paper_curves, repro_curves, cfg=proj_cfg)
                summary.repro_comparisons = comparisons
                summary.findings.extend(f_cmp)
                (workdir / "repro_comparisons.json").write_text(
                    json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                summary.mark(
                    "raw_data_reproduce", "ran",
                    f"复现 {len(repro_curves)} 条曲线 vs 论文 {len(paper_curves)} 条曲线，"
                    f"配对 {len(comparisons)} 组（见 repro_comparisons.json）",
                    count=len(comparisons),
                )
            else:
                summary.mark("raw_data_reproduce", "ran",
                             "未提取到可复现曲线（数据文件/脚本 dump 均无有效点序列）", count=0)
        else:
            summary.mark("raw_data_reproduce", "skipped",
                         "需 --raw-data <dir> 提供原始数据（.npy/.csv/.json）与绘图脚本（--dump 协议）以做复现对表")

        _assign_uids(summary.findings)
        applied = _apply_review(summary.findings, Path(args.review).expanduser().resolve() if args.review else None)
        if applied:
            summary.fingerprint["review_file"] = args.review
            summary.fingerprint["reviewed_findings"] = applied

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

        print(f"[证据目录] {workdir}（已保留；加 --cleanup 可移入回收站）", file=sys.stderr)
        return 0
    except FetchError as e:
        print(f"[拉取失败] {e}", file=sys.stderr)
        return 3
    finally:
        if args.cleanup:
            if _safe_cleanup(workdir):
                print(f"[清理] 已移入回收站：{workdir}", file=sys.stderr)
            else:
                print(f"[清理失败] 未找到可用回收站机制，已保留目录（不硬删）：{workdir}", file=sys.stderr)


def cmd_corpus_scan(args: argparse.Namespace) -> int:
    pdf_dir = Path(args.dir).expanduser().resolve()
    if not pdf_dir.exists():
        print(f"错误: 目录不存在: {pdf_dir}", file=sys.stderr)
        return 2
    proj_cfg = load_project_config([pdf_dir])
    llm_caller = build_llm_caller(args.llm_cmd) if getattr(args, "llm_cmd", None) else None
    findings = analyze_corpus_pdfs(pdf_dir, threshold=args.threshold, cfg=proj_cfg, llm_caller=llm_caller)
    lines = [
        f"# 🔍 跨论文 PDF 复刻/洗稿/兄弟投稿扫描报告 (`{pdf_dir}`)",
        "",
        f"- **命中异常论文对**: `{len(findings)}` 对（曲线相关性阈值 `r >= {args.threshold}`；含位图差分、结果表雷同、正文逐字雷同、数值复用）",
        f"- **LLM 语义增强**: {'已启用（数值复用候选交 LLM 复核）' if llm_caller else '未启用（数值复用仅作 INFO 候选，建议 `--llm-cmd` 复核）'}",
        "",
    ]
    for i, f in enumerate(findings, start=1):
        lines.append(f"{i}. **{ICON[f.severity]} [{f.category}] {f.title}**")
        lines.append(f"   - **位置**: `{f.location}`")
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
    p_chk.add_argument("--config", help="指定 .paperaudit.yml 白名单/阈值配置文件")
    p_chk.add_argument("--out", help="输出 Markdown 报告路径")
    p_chk.add_argument("--html", help="输出可打印单文件 HTML 报告路径")
    p_chk.add_argument("--json", help="输出结构化 JSON 供 Agent 深挖")
    p_chk.add_argument("--workdir", help="指定持久化临时目录（供 Agent 继续读取 PNG 和代码）")
    p_chk.add_argument("--keep-temp", action="store_true", help="保留临时目录（现已默认保留，此参数兼容保留）")
    p_chk.add_argument("--cleanup", action="store_true", help="检查后把证据目录移入系统回收站（默认保留）")
    p_chk.add_argument("--offline", action="store_true", help="离线模式（跳过联网核验 .bib 与 PDF 参考文献）")
    p_chk.add_argument("--llm-cmd", help="外部 LLM 判断命令：prompt 走 stdin，stdout 返回矛盾 JSON 数组")
    p_chk.add_argument("--vlm-cmd", help="外部视觉大模型读图命令：{image} 占位符替换为 PNG 路径，prompt 走 stdin，stdout 返回读表 JSON（辅助证据，不升降确定性告警）")
    p_chk.add_argument("--fetch-truth", action="store_true", help="联网溯源基线真值并回填本地索引（默认关闭）")
    p_chk.add_argument("--max-truth", type=int, default=10, help="联网溯源基线数上限（默认 10）")
    p_chk.add_argument("--source-papers", help="baseline 源论文 PDF 目录，供「压基线」真值对表（识别到的 baseline 清单见报告）")
    p_chk.add_argument("--raw-data", help="原始数据目录（.npy/.npz/.csv/.json 数据文件 + 按 --dump 协议重跑的 .py 绘图脚本），做「重跑复现、逐点比对」最后一层取证")
    p_chk.add_argument("--max-bib-check", type=int, default=80, help="联网核验引文条数上限（默认 80）")
    p_chk.add_argument("--review", help="复核结论 JSON 路径，回填 review_status 与降级证据")
    p_chk.set_defaults(func=cmd_check)

    p_corp = sub.add_parser("corpus-scan", help="跨论文 PDF 语料库复刻/洗稿/兄弟投稿扫描")
    p_corp.add_argument("dir", help="包含多篇 PDF 的本地目录")
    p_corp.add_argument("--threshold", type=float, default=0.97, help="去趋势残差相关系数阈值")
    p_corp.add_argument("--llm-cmd", help="外部 LLM 判断命令：prompt 走 stdin，stdout 返回 JSON（用于数值复用候选复核）")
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
