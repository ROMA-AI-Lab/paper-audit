"""v0.4.2 视觉读图钩子（--vlm-cmd）回归测试。"""

from __future__ import annotations

import json

from paper_audit.analyzers.visual_vlm import (
    build_vlm_caller,
    run_vlm_review,
    summarize_vlm_review,
)
from paper_audit.models import Severity


def _fake_vlm(tmp_path):
    script = tmp_path / "fake_vlm.py"
    script.write_text(
        "import sys, json\n"
        "img = sys.argv[1]\n"
        "prompt = sys.stdin.read()\n"
        "print(json.dumps({'has_table': True, 'img': img, 'plen': len(prompt)}))\n",
        encoding="utf-8",
    )
    return f"python3 {script} {{image}}"


def test_build_vlm_caller_substitutes_image_and_pipes_prompt(tmp_path):
    caller = build_vlm_caller(_fake_vlm(tmp_path))
    out = caller("/tmp/some.png", "hello")
    data = json.loads(out)
    assert data["img"] == "/tmp/some.png"
    assert data["plen"] == len("hello")


def test_run_vlm_review_success_missing_and_failure(tmp_path):
    vf = tmp_path / "visual_forensics"
    vf.mkdir()
    (vf / "a.png").write_bytes(b"x")
    (vf / "b.png").write_bytes(b"y")

    caller = build_vlm_caller(_fake_vlm(tmp_path))
    rels = ["visual_forensics/a.png", "visual_forensics/b.png", "visual_forensics/missing.png"]
    reviews = run_vlm_review(rels, tmp_path, caller)
    assert len(reviews) == 3
    assert reviews[0]["png"] == "visual_forensics/a.png" and "output" in reviews[0]
    assert reviews[1]["png"] == "visual_forensics/b.png" and "output" in reviews[1]
    assert reviews[2]["error"] == "文件不存在"


def test_run_vlm_review_captures_command_failure(tmp_path):
    vf = tmp_path / "visual_forensics"
    vf.mkdir()
    (vf / "a.png").write_bytes(b"x")
    caller = build_vlm_caller("exit 3")
    reviews = run_vlm_review(["visual_forensics/a.png"], tmp_path, caller)
    assert len(reviews) == 1
    assert "error" in reviews[0]


def test_summarize_vlm_review_is_info_only(tmp_path):
    reviews = [
        {"png": "visual_forensics/a.png", "output": '{"has_table": true}'},
        {"png": "visual_forensics/b.png", "error": "boom"},
    ]
    f = summarize_vlm_review(reviews)
    assert f is not None
    assert f.severity == Severity.INFO
    assert f.category == "vlm_review"
    assert "辅助证据" in f.evidence


def test_summarize_vlm_review_empty_returns_none():
    assert summarize_vlm_review([]) is None
