"""SPEC section 5."""
import pytest

from helpers import gold, out
from ptlab.prompt import target_json
from ptlab.reward import reward, reward_func

G = gold(persons=["Ada"], locations=["London"])


def test_perfect_answer():
    assert reward(out(persons=["Ada"], locations=["London"]), G) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "completion",
    [
        "",
        "Ada, London",
        '{"persons": ["Ada"], "locations": ["London"]',
        '{"persons": ["Ada"], "locations": ["London"]}',
        out(persons=["Ada"], locations=["London"]) + " done",
        '{"persons": ["Ada"], "organizations": [], "locations": ["London"], "misc": [], "extra": []}',
    ],
)
def test_invalid_output_earns_nothing(completion):
    assert reward(completion, G) == 0.0


def test_valid_but_empty():
    assert reward(out(), G) == pytest.approx(0.2)
    assert reward(out(), gold()) == pytest.approx(1.0)


def test_hallucination_on_empty_gold():
    assert reward(out(persons=["Ada"]), gold()) == pytest.approx(0.2)


def test_partial_credit():
    assert reward(out(persons=["Ada"]), G) == pytest.approx(0.2 + 0.8 * 2 / 3)


def test_duplicates_do_not_pay():
    once = reward(out(persons=["Ada"]), G)
    assert reward(out(persons=["Ada", "Ada", "Ada"]), G) < once


def test_wrong_type_does_not_pay():
    assert reward(out(organizations=["Ada"], misc=["London"]), G) == pytest.approx(0.2)


def test_trl_reward_func_handles_chat_and_text():
    prompts = [[{"role": "user", "content": "x"}]] * 2
    completions = [[{"role": "assistant", "content": target_json(G)}], [{"role": "assistant", "content": "no"}]]
    gj = [target_json(G), target_json(G)]
    assert reward_func(prompts=prompts, completions=completions, gold_json=gj) == [pytest.approx(1.0), 0.0]
    assert reward_func(prompts=["p"], completions=[target_json(G)], gold_json=gj[:1]) == [pytest.approx(1.0)]
