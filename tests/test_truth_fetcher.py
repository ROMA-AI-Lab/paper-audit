"""按需真值抓取器（truth_fetcher）的单元测试。

网络检索部分用 mock，避免测试依赖外部 API 稳定性；本地索引 + 提取逻辑真测。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_audit.analyzers.truth_fetcher import (
    _norm,
    _title_sim,
    extract_baselines_from_tex,
    load_index,
    lookup_local,
)


def test_norm():
    assert _norm("GedGNN") == _norm("ged gnn")
    assert _norm("A*-Beam") == _norm("a beam")
    assert _norm("ReAct") != _norm("ReactX")


def test_title_sim():
    assert _title_sim("Graph Edit Distance", "Graph Edit Distance Computation") > 0.5
    assert _title_sim("apple", "banana") < 0.3
    assert _title_sim("", "anything") == 0.0


def test_extract_baselines_from_tex():
    tex = (
        r"We compare \textbf{ReAct}~\cite{yao2022react} and "
        r"\textbf{Reflexion}~\cite{shinn2023reflexion}."
    )
    names = extract_baselines_from_tex(tex)
    assert "ReAct" in names
    assert "Reflexion" in names


def test_extract_baselines_dedup():
    tex = r"\textbf{ReAct}~\cite{x} \textbf{ReAct}~\cite{y}"
    names = extract_baselines_from_tex(tex)
    assert names.count("ReAct") == 1


def test_lookup_local(tmp_path: Path):
    idx = {
        "baselines": [
            {"method": "GedGNN", "title": "Computing GED via Neural Graph Matching"},
            {"method": "ReAct", "title": "ReAct: Synergizing Reasoning and Acting"},
        ]
    }
    p = tmp_path / "baselines.json"
    p.write_text(json.dumps(idx), encoding="utf-8")

    from paper_audit.analyzers import truth_fetcher as tf

    orig = tf.DEFAULT_INDEX
    tf.DEFAULT_INDEX = p
    try:
        hit = lookup_local("GedGNN", load_index(p))
        assert hit is not None
        assert "Neural Graph Matching" in hit["title"]
        assert lookup_local("NotExist", load_index(p)) is None
    finally:
        tf.DEFAULT_INDEX = orig


def test_compare_baseline_against_truth_only_lowered():
    from paper_audit.analyzers.truth_fetcher import compare_baseline_against_truth

    # ETH HiKGR 手法：相对真值「只降不升」
    truth = [0.532, 0.433, 0.703, 0.601, 0.711, 0.555]
    reported = [0.432, 0.333, 0.603, 0.501, 0.611, 0.455]  # 每格减 0.1
    cmp = compare_baseline_against_truth("HiKGR", reported, truth)
    assert cmp["status"] == "compared"
    assert cmp["only_lowered"] is True
    assert cmp["lowered"] == 6
    assert cmp["raised"] == 0


def test_compare_baseline_against_truth_no_truth():
    from paper_audit.analyzers.truth_fetcher import compare_baseline_against_truth

    cmp = compare_baseline_against_truth("Unknown", [0.5, 0.6], None)
    assert cmp["status"] == "no_truth"


def test_compare_baseline_against_truth_matches():
    from paper_audit.analyzers.truth_fetcher import compare_baseline_against_truth

    truth = [0.70, 0.71, 0.69]
    reported = [0.70, 0.71, 0.69]  # 完全一致
    cmp = compare_baseline_against_truth("X", reported, truth)
    assert cmp["matches"] == 3
    assert cmp["only_lowered"] is False
