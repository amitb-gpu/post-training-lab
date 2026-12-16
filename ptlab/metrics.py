"""Exact-match entity metrics (SPEC section 6)."""
from collections import Counter

import numpy as np

from ptlab.schema import KEYS, parse_output


def f1(tp, fp, fn):
    total = 2 * tp + fp + fn
    return 1.0 if total == 0 else 2 * tp / total


def counts(pred, gold):
    """Per-type (tp, fp, fn). pred is a parsed answer, or None for an invalid one."""
    result = {}
    for key in KEYS:
        predicted = Counter(s.strip() for s in pred[key]) if pred else Counter()
        truth = Counter({s.strip() for s in gold[key]})
        tp = sum((predicted & truth).values())
        result[key] = (tp, sum(predicted.values()) - tp, sum(truth.values()) - tp)
    return result


def total_counts(pred, gold):
    return tuple(int(x) for x in np.sum(list(counts(pred, gold).values()), axis=0))


def example_counts(output_text, gold):
    return total_counts(parse_output(output_text), gold)


def _prf(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0),
        "recall": tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0),
        "f1": f1(tp, fp, fn),
    }


def score(outputs, golds):
    assert len(outputs) == len(golds) and outputs
    totals = {key: [0, 0, 0] for key in KEYS}
    valid = strict = 0
    for text, gold in zip(outputs, golds):
        pred = parse_output(text)
        valid += pred is not None
        strict += parse_output(text, allow_fence=False) is not None
        for key, values in counts(pred, gold).items():
            totals[key] = [a + b for a, b in zip(totals[key], values)]
    micro = [sum(totals[k][i] for k in KEYS) for i in range(3)]
    return {
        "n": len(outputs),
        "json_validity": valid / len(outputs),
        "strict_validity": strict / len(outputs),
        "micro": _prf(*micro),
        "per_type": {k: _prf(*totals[k]) for k in KEYS},
    }


def paired_bootstrap(base_runs, new_runs, n_boot=10000, seed=13):
    """95% interval for micro F1(new) - micro F1(base), resampling examples.

    Each run is a list of per-example (tp, fp, fn) over the same examples in the same
    order. One resample of examples is applied to every run, then seeds are averaged.
    """
    base = np.asarray(base_runs, dtype=np.float64)  # (seeds, examples, 3)
    new = np.asarray(new_runs, dtype=np.float64)
    n = base.shape[1]
    assert new.shape[1] == n

    def mean_f1(runs, weights):
        tp, fp, fn = (runs[:, :, i] @ weights for i in range(3))  # each (seeds, resamples)
        total = 2 * tp + fp + fn
        return np.where(total > 0, 2 * tp / np.where(total > 0, total, 1), 1.0).mean(axis=0)

    point = float((mean_f1(new, np.ones((n, 1))) - mean_f1(base, np.ones((n, 1))))[0])
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, n_boot, 500):
        size = min(500, n_boot - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size).T.astype(np.float64)
        deltas.append(mean_f1(new, weights) - mean_f1(base, weights))
    lo, hi = np.percentile(np.concatenate(deltas), [2.5, 97.5])
    return {"delta": point, "lo": float(lo), "hi": float(hi)}
