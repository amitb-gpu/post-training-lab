"""Mechanical failure categories and reward-hacking checks (SPEC section 9)."""
from ptlab.metrics import f1, total_counts
from ptlab.reward import reward
from ptlab.schema import KEYS, parse_output

PRECEDENCE = ("broken_json", "wrong_type", "wrong_span", "hallucinated", "missed")


def _contains(longer, shorter):
    a, b = longer.split(), shorter.split()
    return any(a[i : i + len(b)] == b for i in range(len(a) - len(b) + 1))


def categorize(output, gold, text):
    pred = parse_output(output)
    if pred is None:
        return [{"category": "broken_json"}]
    missed = {k: list(dict.fromkeys(s.strip() for s in gold[k])) for k in KEYS}
    extra = []
    for key in KEYS:
        for s in (x.strip() for x in pred[key]):
            if s in missed[key]:
                missed[key].remove(s)
            else:
                extra.append((key, s))
    errors, rest = [], []
    for key, s in extra:
        other = next((k for k in KEYS if k != key and s in missed[k]), None)
        if other:
            missed[other].remove(s)
            errors.append({"category": "wrong_type", "type": key, "pred": s, "gold_type": other})
        else:
            rest.append((key, s))
    for key, s in rest:
        near = next((g for g in missed[key] if _contains(g, s) or _contains(s, g)), None)
        if near:
            missed[key].remove(near)
            errors.append({"category": "wrong_span", "type": key, "pred": s, "gold": near})
        else:
            errors.append({"category": "hallucinated", "type": key, "pred": s, "in_text": s in text})
    errors += [{"category": "missed", "type": k, "gold": s} for k in KEYS for s in missed[k]]
    return errors


def primary_category(errors):
    found = {e["category"] for e in errors}
    return next((c for c in PRECEDENCE if c in found), None)


def hack_checks(outputs, golds, texts):
    n = len(outputs)
    result = {
        "format_only_reward": 0,
        "high_reward_not_exact": 0,
        "predicted_not_in_input": 0,
        "repeated_predictions": 0,
    }
    all_empty = entities = valid = 0
    for output, gold, text in zip(outputs, golds, texts):
        pred = parse_output(output)
        if pred is None:
            continue
        valid += 1
        r, quality = reward(output, gold), f1(*total_counts(pred, gold))
        result["format_only_reward"] += r > 0 and quality == 0
        result["high_reward_not_exact"] += r >= 0.8 and quality < 1
        items = [s.strip() for k in KEYS for s in pred[k]]
        result["predicted_not_in_input"] += sum(s not in text for s in items)
        result["repeated_predictions"] += sum(len(pred[k]) - len({s.strip() for s in pred[k]}) for k in KEYS)
        all_empty += not items
        entities += len(items)
    result["all_empty_share"] = all_empty / n
    result["gold_empty_share"] = sum(not any(g.values()) for g in golds) / n
    result["entities_per_valid_answer"] = entities / valid if valid else 0.0
    return result
