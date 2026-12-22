from __future__ import annotations

import random as py_random
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from paper_audit.analyzers.raster_image import analyze_excel_files, analyze_raster_images
from paper_audit.analyzers.repo_ast import analyze_repo
from paper_audit.analyzers.table_forensics import analyze_latex_tables
from paper_audit.analyzers.vector_prng import (
    ScatterSeries,
    ShadedBand,
    VectorCurve,
    _get_prng_banks,
    analyze_curve_groups,
    analyze_intra_paper_copies,
    analyze_scatter_series,
    analyze_shaded_bands,
    analyze_vector_pdfs_and_tikz,
    match_prng_curve,
)


def test_cs_discrete_05_grid_has_zero_false_positive(tmp_path: Path):
    tex = r"""
\begin{table}
\caption{Node Classification Accuracy (\%) on Benchmark Datasets.}
\begin{tabular}{lcc}
\toprule
Method & Cora & CiteSeer \\
\midrule
GCN & 81.50 & 70.35 \\
GAT & 82.45 & 71.20 \\
SAGE & 80.10 & 69.85 \\
APPNP & 83.05 & 71.80 \\
SGC & 81.00 & 70.15 \\
JKNet & 81.95 & 70.60 \\
GCNII & 84.20 & 72.45 \\
GPRGNN & 83.65 & 72.10 \\
Ours & \textbf{85.15} & \textbf{73.50} \\
\bottomrule
\end{tabular}
\end{table}
"""
    (tmp_path / "clean.tex").write_text(tex, encoding="utf-8")
    findings, _, n_tabs = analyze_latex_tables(tmp_path)
    assert n_tabs == 1
    assert len(findings) == 0


def test_detect_lattice_outlier_and_avg_tampering(tmp_path: Path):
    tex = r"""
\begin{table}
\caption{Accuracy (\%) Results.}
\begin{tabular}{lccc}
Method & Cora & CiteSeer & Avg \\
M1 & 81.50 & 70.50 & 76.00 \\
M2 & 82.00 & 71.00 & 76.50 \\
M3 & 80.50 & 69.50 & 75.00 \\
M4 & 83.00 & 72.00 & 77.50 \\
M5 & 81.00 & 70.00 & 75.50 \\
M6 & 82.50 & 71.50 & 77.00 \\
M7 & 83.50 & 72.50 & 78.00 \\
M8 & 84.00 & 73.00 & 78.50 \\
Ours & \textbf{86.37} & \textbf{75.00} & 82.50 \\
\end{tabular}
\end{table}
"""
    (tmp_path / "tampered.tex").write_text(tex, encoding="utf-8")
    findings, _, _ = analyze_latex_tables(tmp_path)
    titles = [f.title for f in findings]
    assert any("Avg/Mean" in t for t in titles)
    assert any("打破 0/5 离散网格" in t for t in titles)


def test_detect_block_mantissa_collision_and_constant_offset(tmp_path: Path):
    tex = r"""
\begin{table}
\caption{Multi-Dataset Comparison.}
\begin{tabular}{lccccc}
Method & D1 & D2 & D3 & D4 & D5 \\
Baseline & 71.43 & 68.19 & 74.82 & 66.57 & 79.11 \\
Ours & 73.43 & 70.19 & 76.82 & 68.57 & 81.11 \\
\end{tabular}
\end{table}
"""
    (tmp_path / "offset.tex").write_text(tex, encoding="utf-8")
    findings, _, _ = analyze_latex_tables(tmp_path)
    titles = [f.title for f in findings]
    assert any("区块级小数尾数碰撞" in t for t in titles)
    assert any("异常恒定的常量差值" in t for t in titles)


def test_detect_agent_reflex_style_24_curves_smoothed_rng7():
    raw_bank, smooth_bank = _get_prng_banks()
    rng7 = np.random.default_rng(7)
    steps = np.arange(101, dtype=float)
    xs = 100.0 + steps * 2.0
    palette = [
        (32, 112, 176), (255, 128, 16), (48, 160, 48),
        (208, 32, 32), (144, 96, 192), (144, 80, 64),
    ]
    curves: list[VectorCurve] = []
    for k in range(6):
        base = 200.0 + (120.0 + 10.0 * k) * (1.0 - np.exp(-steps / 25.0))
        if k == 5:
            base += 25.0 * np.clip((steps - 20.0) / 80.0, 0.0, 1.0)
        bold_y = base + gaussian_filter1d(rng7.standard_normal(101), sigma=1.5) * 4.5
        curves.append(VectorCurve(page_idx=9, width=2.0, opacity=1.0, color=palette[k], xs=xs, ys=bold_y))
        for _ in range(3):
            faint_y = bold_y + gaussian_filter1d(rng7.standard_normal(101), sigma=1.5) * 6.0
            curves.append(VectorCurve(page_idx=9, width=0.8, opacity=0.25, color=palette[k], xs=xs, ys=faint_y))

    findings = analyze_curve_groups("agent_reflex.pdf", curves, raw_bank, smooth_bank)
    titles = [f.title for f in findings]
    assert any("算术平均严重不符" in t for t in titles)
    assert any("精确命中伪随机数流" in t for t in titles)
    assert any("default_rng(7)" in f.evidence for f in findings)


def test_honest_multi_method_mean_and_runs_zero_false_positive():
    raw_bank, smooth_bank = _get_prng_banks()
    rng = np.random.default_rng(887766)
    steps = np.arange(101, dtype=float)
    xs = 100.0 + steps * 2.0
    palette = [(32, 112, 176), (255, 128, 16), (48, 160, 48)]
    curves: list[VectorCurve] = []
    for k in range(3):
        base = 200.0 + (120.0 + 10.0 * k) * (1.0 - np.exp(-steps / 25.0))
        runs = [base + gaussian_filter1d(rng.standard_normal(101), sigma=1.5) * 6.0 for _ in range(3)]
        bold_y = np.mean(runs, axis=0)
        curves.append(VectorCurve(page_idx=5, width=2.0, opacity=1.0, color=palette[k], xs=xs, ys=bold_y))
        for r_y in runs:
            curves.append(VectorCurve(page_idx=5, width=0.8, opacity=0.25, color=palette[k], xs=xs, ys=r_y))

    findings = analyze_curve_groups("honest.pdf", curves, raw_bank, smooth_bank)
    assert len(findings) == 0


def test_detect_bridge_ema_seed42():
    raw_bank, smooth_bank = _get_prng_banks()
    rs42 = np.random.RandomState(42)
    raw_sig = 0.2 + 0.6 * (1.0 - np.exp(-np.arange(40) / 10.0)) + 0.18 * rs42.randn(40)
    ema = np.zeros(40)
    ema[0] = raw_sig[0]
    for i in range(1, 40):
        ema[i] = 0.85 * ema[i - 1] + 0.15 * raw_sig[i]
    m = match_prng_curve(ema, raw_bank, smooth_bank)
    assert m is not None
    assert "seed(42)" in m[0]


def test_detect_ibec_mvc_decaying_noise_seed42():
    """回归测试：模拟 IBEC-MVC 的指数衰减趋势 + 指数衰减 randn(150) 噪声。"""
    raw_bank, smooth_bank = _get_prng_banks()
    rs42 = np.random.RandomState(42)
    t = np.arange(150, dtype=float)
    y = 0.2 + 0.8 * np.exp(-t / 25.0) + 0.15 * np.exp(-t / 35.0) * rs42.randn(150)
    m = match_prng_curve(y, raw_bank, smooth_bank)
    assert m is not None
    assert "seed(42)" in m[0]
    assert "decay-whitened" in m[0]


def test_detect_ais_bench_shared_x_scatter_and_triage_lognormal():
    """回归测试：模拟 AIS-Bench (#39831) 共享 X 散点 + TRIAGE (#40652) lognormal 散点。"""
    raw_bank, smooth_bank = _get_prng_banks()
    rs42 = np.random.RandomState(42)
    sx = 100.0 + 200.0 * rs42.rand(150)
    sy_blue = 300.0 - 0.3 * sx + 6.0 * rs42.randn(150)
    sy_red = 260.0 - 0.25 * sx + 10.0 * rs42.randn(150)
    scatters = [
        ScatterSeries(page_idx=8, color=(32, 112, 176), xs=sx, ys=sy_blue),
        ScatterSeries(page_idx=8, color=(208, 32, 32), xs=sx.copy(), ys=sy_red),
    ]
    f_ais = analyze_scatter_series("ais_bench.pdf", scatters, raw_bank, smooth_bank)
    titles = [f.title for f in f_ais]
    assert any("X 轴坐标逐点完全一致" in t for t in titles)
    assert any("X 坐标绘制序列精确命中伪随机数流" in t for t in titles)

    # TRIAGE lognormal Panel (b)
    rng7 = np.random.default_rng(7)
    _ = rng7.standard_normal(2400)
    ly = rng7.lognormal(0.0, 0.5, size=52) * 100.0
    lx = np.linspace(100.0, 150.0, 52)
    f_tri = analyze_scatter_series(
        "triage.pdf",
        [ScatterSeries(page_idx=6, color=(48, 160, 48), xs=lx, ys=ly)],
        raw_bank,
        smooth_bank,
    )
    assert any("lognormal" in f.title for f in f_tri)


def test_detect_greenvnf_flat_constant_std_band():
    """回归测试：模拟 GreenVNF 全曲线恒定常数 ±std 误差阴影带。"""
    xs = np.linspace(50.0, 300.0, 60)
    center = 100.0 + 120.0 * (1.0 - np.exp(-np.arange(60) / 15.0))
    flat_hw = np.full(60, 8.5)
    vary_hw = 4.0 + 6.0 * np.exp(-np.arange(60) / 20.0) + np.abs(np.sin(np.arange(60) * 0.3)) * 2.0

    f_fake = analyze_shaded_bands("greenvnf.pdf", [ShadedBand(7, (32, 112, 176), xs, flat_hw, center)])
    f_real = analyze_shaded_bands("honest.pdf", [ShadedBand(7, (32, 112, 176), xs, vary_hw, center)])
    assert len(f_fake) == 1
    assert len(f_real) == 0


def test_detect_rescaled_copied_curve_13_over_11():
    """回归测试：模拟 ReL-WM 将曲线乘以 13/11 并平移冒充另一条实验曲线（无种子依赖）。"""
    rng = np.random.default_rng(918273)  # 故意使用不在字典里的生僻种子
    t = np.arange(60, dtype=float)
    y1 = 100.0 + 80.0 * (1.0 - np.exp(-t / 15.0)) + 8.0 * rng.standard_normal(60)
    y2 = y1 * (13.0 / 11.0) + 15.0
    xs = 80.0 + t * 3.0
    curves = [
        VectorCurve(page_idx=5, width=1.5, opacity=1.0, color=(32, 112, 176), xs=xs, ys=y1),
        VectorCurve(page_idx=7, width=1.5, opacity=1.0, color=(208, 32, 32), xs=xs, ys=y2),
    ]
    findings = analyze_intra_paper_copies("rel_wm.pdf", curves)
    assert len(findings) == 1
    assert "跨图/跨方法曲线波动指纹" in findings[0].title


def test_detect_python_stdlib_random_seed42():
    """回归测试：Python 原生 random.Random(42).gauss() 合成曲线。"""
    raw_bank, smooth_bank = _get_prng_banks()
    pr = py_random.Random(42)
    t = np.arange(50, dtype=float)
    y = 0.3 + 0.5 * (1.0 - np.exp(-t / 12.0)) + 0.05 * np.array([pr.gauss(0, 1) for _ in range(50)])
    m = match_prng_curve(y, raw_bank, smooth_bank)
    assert m is not None
    assert "random.seed(42):gauss" in m[0]


def test_detect_tikz_prng_seed42(tmp_path: Path):
    rs = np.random.RandomState(42)
    xs = np.arange(40)
    ys = 0.5 + 0.35 * (1.0 - np.exp(-xs / 12.0)) + 0.04 * rs.randn(40)
    coords = " ".join(f"({x},{y:.6f})" for x, y in zip(xs, ys))
    tex = f"\\addplot coordinates {{ {coords} }};"
    (tmp_path / "fig.tex").write_text(tex, encoding="utf-8")
    findings, _, curves_cnt, _, _ = analyze_vector_pdfs_and_tikz(tmp_path)
    assert curves_cnt == 1
    assert any("np.random.seed(42):randn" in f.evidence for f in findings)


def test_detect_excel_formulas(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Method"
    ws["B2"] = 81.2
    ws["C2"] = "=B2+0.3"
    ws["D2"] = "=RAND()*5"
    wb.save(tmp_path / "results.xlsx")

    findings, cnt = analyze_excel_files(tmp_path)
    assert cnt == 1
    titles = [f.title for f in findings]
    assert any("随机数" in t for t in titles)
    assert any("硬编码加减乘除" in t for t in titles)


def test_detect_flipped_image_reuse_and_repo_ast(tmp_path: Path):
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    for x in range(200):
        arr[:, x, 0] = int(x * 1.2) % 255
        arr[x // 2 :, x, 1] = 180
    img = Image.fromarray(arr)
    img.save(tmp_path / "fig_a.png")
    img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "fig_b.png")
    findings_img, imgs = analyze_raster_images(tmp_path)
    assert len(imgs) == 2
    assert any("水平镜像翻转复用" in f.title for f in findings_img)

    (tmp_path / "plot_exp.py").write_text(
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "np.random.seed(42)\ny = np.random.randn(30)\nplt.plot(y)\n",
        encoding="utf-8",
    )
    (tmp_path / "plot_schematic.py").write_text(
        "# @schematic\nimport matplotlib.pyplot as plt\nimport numpy as np\n"
        "y = np.random.randn(30)\nplt.plot(y)\n",
        encoding="utf-8",
    )
    findings_ast, py_cnt, _, _ = analyze_repo(tmp_path)
    assert py_cnt == 2
    assert len(findings_ast) == 1
    assert "plot_exp.py" in findings_ast[0].location


_CLEAN_PDF_ROWS = [
    ["Method", "Cora", "CiteSeer", "Avg"],
    ["M1", "81.50", "70.50", "76.00"],
    ["M2", "82.00", "71.00", "76.50"],
    ["M3", "80.50", "69.50", "75.00"],
    ["M4", "83.00", "72.00", "77.50"],
    ["M5", "81.00", "70.00", "75.50"],
    ["M6", "82.50", "71.50", "77.00"],
    ["M7", "83.50", "72.50", "78.00"],
    ["M8", "84.00", "73.00", "78.50"],
    ["Ours", "85.10", "73.50", "79.30"],
]

_TAMPERED_PDF_ROWS = [
    *(_CLEAN_PDF_ROWS[:9]),
    ["Ours", "86.37", "75.00", "82.50"],
]


def _make_grid_pdf(path: Path, rows: list[list[str]], caption: str) -> Path:
    """生成带表格线的合成 PDF，供 find_tables() 端到端提取。"""
    import pymupdf as fitz

    ncols = len(rows[0])
    doc = fitz.open()
    page = doc.new_page(width=60 + 110 * ncols, height=90 + 30 * len(rows))
    x0, y0, cw, rh = 30, 30, 110, 30
    for r in range(len(rows) + 1):
        page.draw_line((x0, y0 + r * rh), (x0 + ncols * cw, y0 + r * rh), width=0.7)
    for c in range(ncols + 1):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + len(rows) * rh), width=0.7)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((x0 + c * cw + 4, y0 + r * rh + 19), value, fontsize=9)
    page.insert_text((x0, y0 + len(rows) * rh + 24), caption, fontsize=9)
    doc.save(path)
    doc.close()
    return path


def test_pdf_find_tables_detects_tampered_results_table(tmp_path: Path):
    from paper_audit.analyzers.pdf_table_forensics import analyze_pdf_tables

    pdf = _make_grid_pdf(tmp_path / "tampered.pdf", _TAMPERED_PDF_ROWS, "Table 1: Accuracy (%) Results.")
    findings, n_tables = analyze_pdf_tables(tmp_path)
    assert n_tables == 1
    titles = [f.title for f in findings]
    assert any("Avg/Mean" in t for t in titles)
    assert any("打破 0/5 离散网格" in t for t in titles)
    assert all(f.category == "pdf_table_forensics" for f in findings)
    assert all("[PDF find_tables 自动提取，需视觉复核]" in f.evidence for f in findings)
    assert all(f.extra.get("source") == "pdf_find_tables" for f in findings)


def test_pdf_find_tables_clean_table_zero_false_positive(tmp_path: Path):
    from paper_audit.analyzers.pdf_table_forensics import analyze_pdf_tables

    _make_grid_pdf(tmp_path / "clean.pdf", _CLEAN_PDF_ROWS, "Table 1: Accuracy (%) Results.")
    findings, n_tables = analyze_pdf_tables(tmp_path)
    assert n_tables == 1
    assert len(findings) == 0


def test_pdf_multiline_cells_expand_into_rows():
    from paper_audit.analyzers.pdf_table_forensics import _build_table

    raw = [
        ["Method", "Cora", "CiteSeer"],
        ["M1\nM2\nM3", "81.50\n82.00\n80.50", "70.50\n71.00\n69.50"],
    ]
    tb = _build_table(raw, "paper.pdf", 6, "Accuracy (%)", 1)
    assert tb is not None
    assert len(tb.rows) == 3
    assert [r[0] for r in tb.rows] == ["M1", "M2", "M3"]
    assert tb.rows[1][1][0].value == 82.00


def test_pdf_composite_mean_header_no_false_avg_alert(tmp_path: Path):
    """回归：'Mean / Med ∆' 是复合指标列，不是算术平均列，不得产生假 HIGH。"""
    from paper_audit.analyzers.pdf_table_forensics import analyze_pdf_tables

    rows = [
        ["Method", "n", "Flips", "Mean / Med D"],
        ["OLMO-3", "498", "403", "+3.22 / +2.78"],
        ["OLMO-3", "438", "339", "+3.09 / +2.71"],
        ["R1-QWEN3", "334", "298", "+3.52 / +2.92"],
        ["MINISTRAL", "186", "169", "+3.19 / +2.75"],
    ]
    _make_grid_pdf(tmp_path / "compound.pdf", rows, "Table H2: Four-cell competitor accounting.")
    findings, n_tables = analyze_pdf_tables(tmp_path)
    assert n_tables == 1
    assert not any("Avg/Mean" in f.title for f in findings)


def test_check_pdf_cli_runs_table_forensics_and_reports_stats(tmp_path: Path):
    """端到端：check --pdf 必须自动跑表格取证并把覆盖数写进 JSON 与报告。"""
    import json
    import subprocess
    import sys

    pdf = _make_grid_pdf(tmp_path / "submission.pdf", _TAMPERED_PDF_ROWS, "Table 1: Accuracy (%) Results.")
    out_md, out_json = tmp_path / "report.md", tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "paper_audit.cli", "check", "--pdf", str(pdf),
         "--out", str(out_md), "--json", str(out_json)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["stats"]["pdf_tables_checked"] >= 1
    assert data["stats"]["tables_checked"] >= 1
    assert "pdf_table_forensics" in {f["category"] for f in data["findings"]}
    assert "纯 PDF 表格取证" in out_md.read_text(encoding="utf-8")
