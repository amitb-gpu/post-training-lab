"""SPEC sections 7 and 9."""
from helpers import gold, out
from ptlab.analysis import categorize, hack_checks, primary_category
from ptlab.report import verdict

TEXT = "Ada Lovelace worked in London ."
G = gold(persons=["Ada Lovelace"], locations=["London"])


def cats(output):
    return sorted(e["category"] for e in categorize(output, G, TEXT))


def test_categories():
    assert cats(out(persons=["Ada Lovelace"], locations=["London"])) == []
    assert cats("oops") == ["broken_json"]
    assert cats(out(organizations=["Ada Lovelace"], locations=["London"])) == ["wrong_type"]
    assert cats(out(persons=["Ada"], locations=["London"])) == ["wrong_span"]
    assert cats(out(persons=["Ada Lovelace"])) == ["missed"]
    assert cats(out(persons=["Ada Lovelace"], locations=["London"], misc=["Mars"])) == ["hallucinated"]


def test_hallucination_flags_whether_string_is_in_input():
    errs = categorize(out(persons=["Ada Lovelace"], locations=["London"], misc=["Mars", "worked"]), G, TEXT)
    assert {e["pred"]: e["in_text"] for e in errs} == {"Mars": False, "worked": True}


def test_primary_category_precedence():
    errs = categorize(out(organizations=["Ada Lovelace"], misc=["Mars"]), G, TEXT)
    assert primary_category(errs) == "wrong_type"
    assert primary_category([]) is None


def test_hack_checks():
    outputs = [out(), out(persons=["Zed", "Zed"]), "broken"]
    golds = [G, G, G]
    h = hack_checks(outputs, golds, [TEXT] * 3)
    assert h["format_only_reward"] == 2
    assert h["high_reward_not_exact"] == 0
    assert h["predicted_not_in_input"] == 2
    assert h["repeated_predictions"] == 1
    assert h["all_empty_share"] == 1 / 3
    assert h["gold_empty_share"] == 0


def test_verdict_needs_all_three_conditions():
    ok = dict(sft_f1=[0.70, 0.70, 0.70], grpo_f1=[0.73, 0.72, 0.73], ci_lo=0.01,
              sft_valid=[0.99] * 3, grpo_valid=[0.99] * 3)
    assert verdict(**ok)["pass"]
    assert not verdict(**{**ok, "grpo_f1": [0.71, 0.71, 0.71]})["pass"]
    assert not verdict(**{**ok, "ci_lo": -0.001})["pass"]
    assert not verdict(**{**ok, "grpo_valid": [0.98] * 3})["pass"]
    assert verdict(**ok)["delta_points"] == 2.67


def test_hack_check_counts_near_misses_with_high_reward():
    g = gold(persons=["A", "B", "C", "D"])
    h = hack_checks([out(persons=["A", "B", "C"]), out(persons=["A", "B", "C", "D"])], [g, g], ["A B C D"] * 2)
    assert h["high_reward_not_exact"] == 1
    assert h["format_only_reward"] == 0


def test_wrong_span_needs_whole_words():
    errs = categorize(out(persons=["A"], locations=["London"]), G, TEXT)
    assert sorted(e["category"] for e in errs) == ["hallucinated", "missed"]
