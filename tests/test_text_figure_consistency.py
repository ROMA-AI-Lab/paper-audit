"""文本↔图表一致性检测（text_figure_consistency）的单元测试。

事实卡抽取真测；LLM 判断用 mock llm_caller，验证编排逻辑而非真实模型。
"""

from __future__ import annotations

import json

from paper_audit.analyzers.text_figure_consistency import (
    FactCard,
    extract_all_cards,
    extract_claim_cards,
    judge_consistency,
)


def test_extract_claim_cards_basic():
    tex = "Our method achieves 95.2% accuracy, outperforming all baselines by 3.1%."
    cards = extract_claim_cards(tex)
    assert len(cards) >= 1
    c = cards[0]
    assert c.kind == "claim"
    assert 95.2 in c.numbers
    assert c.metric == "accuracy"


def test_extract_claim_cards_chinese():
    tex = "我们的方法在 ALFWorld 上达到 87.5% 成功率，比 ReAct 提升 12.3 个百分点。"
    cards = extract_claim_cards(tex)
    assert len(cards) >= 1
    assert 87.5 in cards[0].numbers


def test_extract_claim_cards_skips_plain_text():
    # 纯描述无指标/比较词的句子不应被抽成声称
    tex = "We evaluate on five benchmarks and report the average performance."
    cards = extract_claim_cards(tex)
    # "five" 不是数字，且无指标词/比较词 → 不抽
    assert len(cards) == 0


def test_extract_all_cards_combines():
    tex = "Our approach improves F1 by 5% over SOTA."
    cards = extract_all_cards(tex, parsed_tables=None)
    assert any(c.kind == "claim" for c in cards)


def test_judge_consistency_offline():
    cards = [FactCard(kind="claim", text="we get 95% accuracy", numbers=[95.0])]
    # 无 llm_caller → 离线，返回空
    assert judge_consistency(cards, llm_caller=None) == []


def test_judge_consistency_with_llm():
    cards = [
        FactCard(kind="claim", text="我们准确率 95%", numbers=[95.0], metric="accuracy"),
        FactCard(kind="table_cell", text="表格数值", numbers=[85.0], metric="accuracy"),
    ]

    def fake_llm(prompt: str) -> str:
        return json.dumps(
            [
                {
                    "conflict": True,
                    "reason": "正文声称 95%，表格仅 85%",
                    "cards": [0, 1],
                }
            ],
            ensure_ascii=False,
        )

    findings = judge_consistency(cards, llm_caller=fake_llm)
    assert len(findings) == 1
    assert findings[0].category == "text_figure_consistency"
    assert findings[0].severity.value == "HIGH"


def test_judge_consistency_no_conflict():
    cards = [FactCard(kind="claim", text="we get 90%", numbers=[90.0])]

    def fake_llm(prompt: str) -> str:
        return "[]"

    findings = judge_consistency(cards, llm_caller=fake_llm)
    assert findings == []
