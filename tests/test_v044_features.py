"""v0.4.4 特性测试：--raw-data 原始数据复现对表。"""

from __future__ import annotations

import json

import numpy as np

from paper_audit.analyzers.raw_data_reproduce import (
    ReproducedCurve,
    _array_to_curves,
    _compare_pair,
    _json_to_curves,
    collect_paper_curves,
    compare_curves,
    load_repro_curves,
)
from paper_audit.config import ProjectConfig
from paper_audit.models import Severity


def _sigmoid(x, k=10.0, x0=0.5):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


# ── 数据格式解析 ──


def test_array_1d():
    y = np.arange(10, dtype=float)
    curves = _array_to_curves(y, "a.npy")
    assert len(curves) == 1
    assert curves[0].xs.size == 10
    assert curves[0].ys[0] == 0.0 and curves[0].ys[-1] == 9.0


def test_array_2d_xy():
    arr = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2])
    curves = _array_to_curves(arr, "a.npy")
    assert len(curves) == 1
    assert curves[0].ys[-1] == 81.0


def test_array_2d_multicol():
    arr = np.random.default_rng(0).random((10, 4))
    curves = _array_to_curves(arr, "a.npy")
    assert len(curves) == 4


def test_json_list_and_dict():
    lst = [{"name": "a", "x": [0, 1, 2, 3], "y": [0, 1, 2, 3]}]
    assert len(_json_to_curves(lst, "j.json")) == 1
    dct = {"x": [0, 1, 2, 3], "y": [3, 2, 1, 0]}
    assert len(_json_to_curves(dct, "j.json")) == 1
    named = {"c1": {"x": [0, 1, 2, 3], "y": [0, 1, 2, 3]}}
    assert len(_json_to_curves(named, "j.json")) == 1


# ── 比对核心 ──


def test_compare_pair_match():
    x1 = np.linspace(0, 1, 100)
    y1 = _sigmoid(x1)
    x2 = np.linspace(0, 1, 60)
    y2 = _sigmoid(x2)
    m = _compare_pair(x1, y1, x2, y2)
    assert m is not None
    assert m["rmse"] < 0.01 and m["pearson_r"] > 0.999


def test_compare_pair_mismatch():
    x = np.linspace(0, 1, 100)
    m = _compare_pair(x, _sigmoid(x), x, np.linspace(0, 1, 100))
    assert m is not None
    assert m["rmse"] > 0.1


def test_compare_curves_judge():
    paper = [ReproducedCurve("p1", "pdf", np.linspace(0, 1, 100), _sigmoid(np.linspace(0, 1, 100)))]
    good = [ReproducedCurve("r1", "data", np.linspace(0, 1, 50), _sigmoid(np.linspace(0, 1, 50)))]
    bad = [ReproducedCurve("r1", "data", np.linspace(0, 1, 100), np.linspace(0, 1, 100))]
    cfg = ProjectConfig()

    f1, c1 = compare_curves(paper, good, cfg)
    assert c1[0]["label"] == "match" and f1 == []

    f2, c2 = compare_curves(paper, bad, cfg)
    assert c2[0]["label"] == "mismatch"
    assert any(f.severity == Severity.HIGH for f in f2)


def test_compare_curves_unmatched_repro():
    paper = [ReproducedCurve("p1", "pdf", np.linspace(0, 1, 50), _sigmoid(np.linspace(0, 1, 50)))]
    repro = [
        ReproducedCurve("r1", "data", np.linspace(0, 1, 50), _sigmoid(np.linspace(0, 1, 50))),
        ReproducedCurve("r2", "data", np.linspace(0, 1, 50), np.linspace(0, 1, 50)),
    ]
    _, c = compare_curves(paper, repro, ProjectConfig())
    # 只有 1 条能配对，另 1 条进未配对 INFO
    assert len(c) == 1


# ── 数据文件/脚本加载 ──


def test_load_repro_curves_data_files(tmp_path):
    x = np.linspace(0, 1, 20)
    np.save(tmp_path / "a.npy", np.column_stack([x, _sigmoid(x)]))
    (tmp_path / "b.csv").write_text("0,0\n1,0.5\n2,0.7\n3,0.9\n4,1.0\n")
    curves, findings, stats = load_repro_curves(tmp_path, tmp_path / "work", ProjectConfig())
    assert stats["data_files"] == 2
    assert len(curves) == 2


def test_load_repro_curves_dump_script(tmp_path):
    script = tmp_path / "plot.py"
    script.write_text(
        "import sys, json, numpy as np\n"
        "out = sys.argv[sys.argv.index('--dump') + 1]\n"
        "x = np.linspace(0, 1, 20); y = np.sin(x)\n"
        "json.dump([{'name':'c','x':x.tolist(),'y':y.tolist()}], open(out, 'w'))\n"
    )
    curves, findings, stats = load_repro_curves(tmp_path, tmp_path / "work", ProjectConfig())
    assert stats["scripts_ok"] == 1
    assert len(curves) == 1
    assert curves[0].name == "c"


def test_load_repro_curves_missing_dir(tmp_path):
    curves, findings, stats = load_repro_curves(tmp_path / "nope", tmp_path / "work", ProjectConfig())
    assert curves == [] and stats["data_files"] == 0
    assert any("不存在" in f.title for f in findings)


# ── 论文侧曲线收集（最小 PDF） ──


def test_collect_paper_curves_minimal_pdf(tmp_path):
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page()
    # 画一条 ≥15 点、x 单调递增、y 波动明显的折线（满足 _flush_polyline 的提取条件）
    p = fitz.Point
    pts = [p(50 + i * 15, 300 - 200 * np.sin(i / 2.0)) for i in range(20)]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(1, 0, 0), width=1.5, closePath=False)
    shape.commit()
    pdf = tmp_path / "paper.pdf"
    doc.save(str(pdf))
    doc.close()

    curves = collect_paper_curves([tmp_path], ProjectConfig())
    assert len(curves) >= 1
    assert curves[0].xs.size >= 15
