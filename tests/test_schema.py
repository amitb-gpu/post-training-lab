"""SPEC section 2."""
import pytest

from helpers import gold, out
from ptlab.schema import parse_output


def test_valid_object():
    assert parse_output(out(persons=["Ada"])) == gold(persons=["Ada"])


def test_surrounding_whitespace_is_fine():
    assert parse_output("\n  " + out() + "  \n") == gold()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not json",
        '{"persons": [',
        "[]",
        '"x"',
        "null",
        '{"persons": [], "organizations": [], "locations": []}',
        '{"persons": [], "organizations": [], "locations": [], "misc": [], "dates": []}',
        '{"persons": "Ada", "organizations": [], "locations": [], "misc": []}',
        '{"persons": [1], "organizations": [], "locations": [], "misc": []}',
        '{"persons": [""], "organizations": [], "locations": [], "misc": []}',
        '{"persons": ["  "], "organizations": [], "locations": [], "misc": []}',
        '{"persons": [null], "organizations": [], "locations": [], "misc": []}',
        '{"persons": [["Ada"]], "organizations": [], "locations": [], "misc": []}',
        '{"persons": NaN, "organizations": [], "locations": [], "misc": []}',
        '{"persons": ["Ada"], "persons": [], "organizations": [], "locations": [], "misc": []}',
    ],
)
def test_invalid_outputs(text):
    assert parse_output(text) is None


@pytest.mark.parametrize("tag", ["json", ""])
def test_single_whole_fence_is_removed(tag):
    text = f"```{tag}\n{out(persons=['Ada'])}\n```"
    assert parse_output(text) == gold(persons=["Ada"])
    assert parse_output(text, allow_fence=False) is None


@pytest.mark.parametrize(
    "text",
    [
        "Here you go: " + out(),
        out() + " Hope this helps!",
        out() + out(),
        "Sure:\n```json\n" + out() + "\n```",
        "```json\n" + out() + "\n```\nDone.",
    ],
)
def test_text_around_json_is_invalid(text):
    assert parse_output(text) is None
