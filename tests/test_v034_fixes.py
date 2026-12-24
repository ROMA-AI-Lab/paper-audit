"""v0.3.4 修复项回归测试：review uid 编号、引文 429 覆盖缺口、统计 n 匹配收紧、
truth 空转提示、LLM 分批、vector_prng 主线冒烟。"""

from __future__ import annotations

import json

import numpy as np

from paper_audit.analyzers.bib_verifier import _verify_entries
from paper_audit.analyzers.statistical_feasibility import analyze_statistical_feasibility
from paper_audit.analyzers.text_figure_consistency import FactCard, judge_consistency
from paper_audit.analyzers.truth_fetcher import detect_truth_discrepancy
from paper_audit.cli import _apply_review, _assign_uids
from paper_audit.config import ProjectConfig
from paper_audit.models import Finding, Severity


# ── 1. review 用 uid 匹配（修「分组重排后 index 错位」） ────────────────────

def test_apply_review_by_uid(tmp_path):
    findings = [
        Finding("pdf_bitmap", Severity.HIGH, "近重复位图", "a.pdf", "dHash=0", "核对"),
        Finding("bib_verifier", Severity.MEDIUM, "引文待核实", "a.pdf:[Ref 51]", "标题命中", "核对"),
    ]
    _assign_uids(findings)
    assert findings[0].uid == "#1" and findings[1].uid == "#2"

    review = tmp_path / "review.json"
    review.write_text(
        json.dumps({"rules": [{"uid": "#2", "status": "downgraded", "evidence": "核实原论文无误"}]}),
        encoding="utf-8",
    )
    n = _apply_review(findings, review)
    assert n == 1
    # 精确命中 #2，而不是误打到全局第 1 条
    assert findings[0].review_status == "pending"
    assert findings[1].review_status == "downgraded"
    assert "核实原论文无误" in findings[1].review_evidence


# ── 2. 引文 429 记为覆盖缺口，绝不判「未检索到」 ─────────────────────────────

def test_verify_entries_openalex_429_is_coverage_gap(monkeypatch):
    import paper_audit.analyzers.bib_verifier as bv

    calls = []

    class FakeResp429:
        status_code = 429

        def json(self):
            return {}

    class FakeResp200Empty:
        status_code = 200

        def json(self):
            return {"message": {"items": []}}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, *a, **kw):
            calls.append(url)
            if "openalex" in url:
                return FakeResp429()
            return FakeResp200Empty()

    monkeypatch.setattr(bv.httpx, "Client", FakeClient)
    entries = [
        {
            "loc": "paper.pdf:[Ref 1]",
            "key": "ref1",
            "title": "Some very real paper title about graph learning",
            "year": "2020",
            "authors": "Smith, John",
            "venue": "Conference",
        }
    ]
    findings, cnt = _verify_entries(entries, offline=False, max_check=80, cfg=ProjectConfig(), label="test")
    assert cnt == 1
    # 覆盖缺口提示存在
    assert any(f.severity == Severity.INFO and "未能核验" in f.title for f in findings)
    # 绝不误报「未检索到」
    assert not any(f.severity == Severity.MEDIUM and "未检索到" in f.title for f in findings)


# ── 3. 统计可行性：datasets 不再被当成样本量 n ──────────────────────────────

def test_statistical_feasibility_does_not_treat_datasets_as_n(tmp_path):
    # "10 datasets" 不是符号秩检验的 n；去掉 datasets 后不应触发「低于 n=10 下限」
    tex = (
        r"We use the Wilcoxon signed-rank test across 10 datasets. "
        r"Table reports p = 1e-5 for Cosine."
    )
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    findings = analyze_statistical_feasibility(tmp_path)
    assert not any(f.severity == Severity.HIGH and "理论下限" in f.title for f in findings)


def test_statistical_feasibility_still_catches_n_equals(tmp_path):
    # 明确写 n = 16 时仍应抓出低于下限的 p
    tex = (
        r"We use the Wilcoxon signed-rank test with n = 16. "
        r"Table reports p = 1.61e-5 for Cosine."
    )
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    findings = analyze_statistical_feasibility(tmp_path)
    highs = [f for f in findings if f.severity == Severity.HIGH and "理论下限" in f.title]
    assert len(highs) == 1
    assert highs[0].extra["n"] == 16


# ── 4. truth 空转提示：命中索引但 truth 未录入时出 INFO ───────────────────────

def test_detect_truth_discrepancy_reports_missing_truth(tmp_path, monkeypatch):
    import paper_audit.analyzers.truth_fetcher as tf

    idx_path = tmp_path / "baselines.json"
    idx_path.write_text(
        json.dumps(
            {
                "baselines": [
                    {"method": "HiKGR", "title": "Some Paper", "truth": None},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(tf, "DEFAULT_INDEX", idx_path)

    # 构造一个最小 ParsedTable 替身：rows 为 [(row_name, [CellNum, ...])]
    class Cell:
        def __init__(self, value):
            self.value = value

    class Table:
        file_rel = "main.tex"
        line_no = 10

    tb = Table()
    tb.rows = [("HiKGR", [Cell(0.5), Cell(0.6)])]

    findings = detect_truth_discrepancy([tb], index_path=idx_path)
    infos = [f for f in findings if f.severity == Severity.INFO]
    assert any("真值未录入" in f.title for f in infos)


# ── 5. LLM 判断分批，避免单 prompt 超长 ─────────────────────────────────────

def test_judge_consistency_batches_large_card_set():
    cards = [FactCard(kind="claim", text=f"method improves accuracy to {90 + i % 5}%", numbers=[90.0 + i % 5]) for i in range(250)]
    call_count = 0

    def fake_llm(prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        return "[]"

    findings = judge_consistency(cards, llm_caller=fake_llm, batch_size=100)
    assert call_count == 3  # ceil(250 / 100)
    assert findings == []


# ── 6. vector_prng 主线冒烟：确定性趋势曲线不误报 PRNG ───────────────────────

def test_match_prng_curve_returns_none_for_deterministic_signal():
    from paper_audit.analyzers.vector_prng import _get_prng_banks, match_prng_curve

    raw, smooth = _get_prng_banks()
    x = np.linspace(0, 4 * np.pi, 60)
    y = np.sin(x) + 0.3 * np.sin(3 * x) + 0.15 * np.sin(7 * x)
    assert match_prng_curve(y, raw, smooth) is None


def test_intra_paper_copies_detects_duplicate_curve():
    from paper_audit.analyzers.vector_prng import VectorCurve, analyze_intra_paper_copies

    rng = np.random.default_rng(7)
    ys = rng.normal(size=80).cumsum() * 0.3  # 带噪声波动，roughness 足够
    xs = np.linspace(0, 100, 80)
    c1 = VectorCurve(page_idx=1, width=1.0, opacity=1.0, color=(0, 0, 0), xs=xs, ys=ys)
    c2 = VectorCurve(page_idx=2, width=1.0, opacity=1.0, color=(0, 0, 0), xs=xs, ys=ys.copy())
    findings = analyze_intra_paper_copies("paper.pdf", [c1, c2])
    assert any(f.severity == Severity.HIGH and f.category == "copied_curve" for f in findings)
