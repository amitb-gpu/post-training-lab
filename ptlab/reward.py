"""Verifiable reward (SPEC section 5). Uses the same parser and matcher as the metrics."""
import json

from ptlab.metrics import f1, total_counts
from ptlab.schema import parse_output

VALID_BONUS = 0.2


def reward(completion, gold):
    pred = parse_output(completion)
    if pred is None:
        return 0.0
    return VALID_BONUS + (1 - VALID_BONUS) * f1(*total_counts(pred, gold))


def _text(completion):
    return completion if isinstance(completion, str) else completion[-1]["content"]


def reward_func(prompts, completions, gold_json, **kwargs):
    """TRL GRPOTrainer reward signature; gold_json is a dataset column."""
    return [reward(_text(c), json.loads(g)) for c, g in zip(completions, gold_json)]
