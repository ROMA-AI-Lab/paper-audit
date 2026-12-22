from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

from paper_audit.analyzers.raster_image import analyze_excel_files, analyze_raster_images
from paper_audit.analyzers.repo_ast import analyze_repo
from paper_audit.analyzers.table_forensics import analyze_latex_tables
from paper_audit.analyzers.vector_prng import analyze_vector_pdfs_and_tikz


def test_cs_discrete_05_grid_has_zero_false_positive(tmp_path: Path):
    """真实的 CS Accuracy 表格（N=200, M=10 -> 末位全为 0 或 5）不应误报。"""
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
    """应检出：打破 0/5 离散网格的孤立改数 + 未同步更新的 Avg 均值。"""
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
    """应检出跨行区块级尾数碰撞与恒定常量偏移（如直接加 2.00）。"""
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


def test_detect_tikz_prng_seed42(tmp_path: Path):
    """应精准抓出 TikZ 中用 np.random.seed(42) 伪造的曲线。"""
    rs = np.random.RandomState(42)
    xs = np.arange(40)
    ys = 0.5 + 0.35 * (1.0 - np.exp(-xs / 12.0)) + 0.04 * rs.randn(40)
    coords = " ".join(f"({x},{y:.6f})" for x, y in zip(xs, ys))
    tex = f"\\addplot coordinates {{ {coords} }};"
    (tmp_path / "fig.tex").write_text(tex, encoding="utf-8")
    findings, _ = analyze_vector_pdfs_and_tikz(tmp_path)
    assert any("np.random.seed(42):randn" in f.evidence for f in findings)


def test_detect_excel_formulas(tmp_path: Path):
    """应抓出 Excel 中的 =RAND() 与 =B2+0.3 推演公式。"""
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


def test_detect_flipped_image_reuse(tmp_path: Path):
    """应抓出水平镜像翻转复用的位图。"""
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    for x in range(200):
        arr[:, x, 0] = int(x * 1.2) % 255
        arr[x // 2 :, x, 1] = 180
    img = Image.fromarray(arr)
    img.save(tmp_path / "fig_a.png")
    img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "fig_b.png")

    findings, imgs = analyze_raster_images(tmp_path)
    assert len(imgs) == 2
    assert any("水平镜像翻转复用" in f.title for f in findings)


def test_detect_repo_ast_rng_in_plot_script(tmp_path: Path):
    """应抓出绘图脚本中的随机数调用，但放行声明了 @schematic 的示意图脚本。"""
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
    findings, py_cnt, _, _ = analyze_repo(tmp_path)
    assert py_cnt == 2
    assert len(findings) == 1
    assert "plot_exp.py" in findings[0].location
