"""v0.3.3 升级项回归测试：逐像素差分分级、统计可行性、引文四元组、覆盖度与复核状态。"""

from __future__ import annotations

import json
import numpy as np

from paper_audit.analyzers.bib_verifier import _parse_bib_entries, _verify_entries
from paper_audit.analyzers.pdf_bitmap_forensics import _classify_pair, _pair_diff_profile
from paper_audit.analyzers.statistical_feasibility import analyze_statistical_feasibility
from paper_audit.cli import _apply_review
from paper_audit.config import ProjectConfig
from paper_audit.models import AuditSummary, Finding, Severity
from paper_audit.report import render_html, render_markdown


def test_pair_diff_classifies_shared_axis_as_low():
    base = np.full((100, 100), 200, dtype=np.uint8)
    # 共享坐标轴场景：曲线位置不同造成绘图区局部 ~3% 差异，整图差异很小
    a = base.copy()
    b = base.copy()
    b[30:35, 20:80] = 40
    prof = _pair_diff_profile(a, b)
    cfg = ProjectConfig()
    sev, title, ev = _classify_pair(prof, cfg)
    assert sev == Severity.LOW
    assert "共享坐标轴" in title
    assert "绘图区内部差异" in ev


def test_pair_diff_classifies_exact_copy_as_high():
    a = np.full((100, 100), 200, dtype=np.uint8)
    b = a.copy()
    prof = _pair_diff_profile(a, b)
    sev, title, _ = _classify_pair(prof, ProjectConfig())
    assert sev == Severity.HIGH
    assert prof["interior_diff"] == 0.0


def test_pair_diff_classifies_interior_change_as_medium():
    a = np.full((100, 100), 200, dtype=np.uint8)
    b = a.copy()
    b[20:50, 20:50] = 40
    prof = _pair_diff_profile(a, b)
    sev, _, _ = _classify_pair(prof, ProjectConfig())
    assert sev == Severity.MEDIUM


def test_statistical_feasibility_catches_impossible_wilcoxon_p(tmp_path):
    tex = r"""
    We compare all methods with the Wilcoxon signed-rank test over n = 16 datasets.
    Table VI reports p = 1.61e-5 for Cosine, and p = 5.31e-4 for Euclidean.
    """
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    findings = analyze_statistical_feasibility(tmp_path)
    highs = [f for f in findings if f.severity == Severity.HIGH]
    assert len(highs) == 1
    assert "1.610e-05" in highs[0].title or "1.610e-05" in highs[0].evidence
    assert highs[0].extra["n"] == 16


def test_statistical_feasibility_catches_invalid_p(tmp_path):
    (tmp_path / "main.tex").write_text("The improvement is significant with p = 0.0000.", encoding="utf-8")
    findings = analyze_statistical_feasibility(tmp_path)
    assert any(f.severity == Severity.HIGH and "非法 p 值" in f.title for f in findings)


def test_parse_bib_entries_extracts_four_tuple(tmp_path):
    bib = tmp_path / "refs.bib"
    bib.write_text(
        '@article{vidal2016, title={Robust principal component analysis}, '
        'author={Vidal, Rene and Ma, Yi and Sastry, S. Shankar}, '
        'year={2016}, journal={Journal of the ACM}}',
        encoding="utf-8",
    )
    entries = _parse_bib_entries(bib)
    assert len(entries) == 1
    assert entries[0]["title"] == "Robust principal component analysis"
    assert entries[0]["year"] == "2016"
    assert "Vidal" in entries[0]["authors"]
    assert "Journal of the ACM" in entries[0]["venue"]


def test_verify_entries_flags_mismatched_authors_and_year(monkeypatch):
    import paper_audit.analyzers.bib_verifier as bv

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "results": [
                    {
                        "title": "Robust principal component analysis",
                        "publication_year": 2011,
                        "authorships": [{"author": {"display_name": "Emmanuel J. Candes"}}],
                        "primary_location": {"source": {"display_name": "Journal of the ACM"}},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **kw):
            return FakeResp()

    monkeypatch.setattr(bv.httpx, "Client", FakeClient)
    entries = [
        {
            "loc": "paper.pdf:[Ref 51]",
            "key": "ref51",
            "title": "Robust principal component analysis",
            "year": "2016",
            "authors": "Vidal, Rene; Ma, Yi; Sastry, S. Shankar",
            "venue": "Journal of the ACM",
        }
    ]
    findings, cnt = _verify_entries(entries, offline=False, max_check=80, cfg=ProjectConfig(), label="test")
    assert cnt == 1
    assert any(f.severity == Severity.HIGH and "张冠李戴" in f.title for f in findings)


def test_config_threshold_override():
    cfg = ProjectConfig(thresholds={"bib_title_similarity": 0.95})
    assert cfg.threshold("bib_title_similarity") == 0.95
    assert cfg.threshold("bitmap_dhash_hamming") == 2.0


def test_review_status_and_coverage_in_reports():
    s = AuditSummary(pdf_source="a.pdf")
    s.mark("pdf_tables", "ran", count=9)
    s.mark("truth_fetcher_online", "skipped", "需 --fetch-truth")
    s.fingerprint = {"engine_version": "0.3.3", "generated_at": "2026-12-24T21:00:00", "inputs": {}}
    s.findings.append(
        Finding("pdf_bitmap", Severity.HIGH, "近重复", "a.pdf", "证据", "建议", review_status="downgraded",
                review_evidence="逐像素差分 1.62%，共享坐标轴")
    )
    md = render_markdown(s)
    assert "已降级" in md
    assert "逐像素差分 1.62%" in md
    assert "覆盖度与运行指纹" in md
    assert "pdf_tables" in md and "truth_fetcher_online" in md
    assert "不是造假认定" in md
    html_out = render_html(s)
    assert "已降级" in html_out and "覆盖度与运行指纹" in html_out


def test_apply_review_by_index_and_match(tmp_path):
    f1 = Finding("pdf_bitmap", Severity.HIGH, "近重复位图", "a.pdf", "dHash=0", "核对")
    f2 = Finding("bib_verifier", Severity.HIGH, "引文张冠李戴", "a.pdf:[Ref 51]", "标题命中", "核对")
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            {
                "rules": [
                    {"index": 1, "status": "downgraded", "evidence": "共享坐标轴"},
                    {"match": "Ref 51", "status": "confirmed", "evidence": "核实原论文"},
                ]
            }
        ),
        encoding="utf-8",
    )
    n = _apply_review([f1, f2], review)
    assert n == 2
    assert f1.review_status == "downgraded" and "共享坐标轴" in f1.review_evidence
    assert f2.review_status == "confirmed"
