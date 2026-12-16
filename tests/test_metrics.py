"""SPEC section 6."""
import pytest

from helpers import gold, out
from ptlab.metrics import counts, example_counts, f1, paired_bootstrap, score


def test_f1_formula():
    assert f1(2, 1, 1) == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert f1(0, 0, 0) == 1.0
    assert f1(0, 3, 0) == 0.0
    assert f1(0, 0, 3) == 0.0


def test_type_matters():
    g = gold(persons=["Paris"])
    assert example_counts(out(locations=["Paris"]), g) == (0, 1, 1)
    c = counts(gold(locations=["Paris"]), g)
    assert c["locations"] == (0, 1, 0)
    assert c["persons"] == (0, 0, 1)


def test_match_is_exact():
    g = gold(persons=["Ada Lovelace"])
    assert example_counts(out(persons=["ada lovelace"]), g) == (0, 1, 1)
    assert example_counts(out(persons=["Ada"]), g) == (0, 1, 1)
    assert example_counts(out(persons=["  Ada Lovelace "]), g) == (1, 0, 0)


def test_duplicate_prediction_is_a_false_positive():
    g = gold(persons=["Ada"])
    assert example_counts(out(persons=["Ada", "Ada", "Ada"]), g) == (1, 2, 0)


def test_invalid_output_predicts_nothing():
    g = gold(persons=["Ada"], misc=["Python"])
    assert example_counts("garbage", g) == (0, 0, 2)


def test_score_micro_and_per_type():
    golds = [gold(persons=["A", "B"]), gold(locations=["C"]), gold(organizations=["D"])]
    outputs = [out(persons=["A"], misc=["Z"]), out(locations=["C"]), "broken"]
    s = score(outputs, golds)
    assert s["n"] == 3
    assert s["json_validity"] == pytest.approx(2 / 3)
    assert (s["micro"]["tp"], s["micro"]["fp"], s["micro"]["fn"]) == (2, 1, 2)
    assert s["micro"]["f1"] == pytest.approx(4 / 7)
    assert s["micro"]["precision"] == pytest.approx(2 / 3)
    assert s["micro"]["recall"] == pytest.approx(1 / 2)
    assert s["per_type"]["persons"]["f1"] == pytest.approx(2 / 3)
    assert s["per_type"]["locations"]["f1"] == 1.0
    assert s["per_type"]["organizations"]["f1"] == 0.0
    assert s["per_type"]["misc"]["f1"] == 0.0


def test_micro_is_not_macro_of_examples():
    golds = [gold(persons=["A"]), gold(persons=["B", "C", "D"])]
    s = score([out(persons=["A"]), out()], golds)
    assert s["micro"]["f1"] == pytest.approx(2 / 5)


def test_strict_validity_reported_separately():
    fenced = "```json\n" + out() + "\n```"
    s = score([fenced, out()], [gold(), gold()])
    assert s["json_validity"] == 1.0
    assert s["strict_validity"] == 0.5


def test_bootstrap_is_paired():
    # B beats A by the same amount on every example, while examples differ a lot.
    a = [(0, 0, 4), (4, 0, 0)] * 100
    b = [(1, 0, 3), (4, 0, 0)] * 100
    same = paired_bootstrap([a], [a], n_boot=500, seed=1)
    assert same["delta"] == 0 and same["lo"] == 0 and same["hi"] == 0
    res = paired_bootstrap([a], [b], n_boot=500, seed=1)
    assert res["delta"] == pytest.approx(f1(500, 0, 300) - f1(400, 0, 400))
    assert 0 < res["lo"] <= res["delta"] <= res["hi"]


def test_bootstrap_averages_seeds():
    a = [(1, 0, 1)] * 20
    up = [(2, 0, 0)] * 20
    res = paired_bootstrap([a, a], [up, a], n_boot=50, seed=1)
    assert res["delta"] == pytest.approx((1.0 - f1(20, 0, 20)) / 2)
