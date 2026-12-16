"""Turn saved predictions into the tables, verdict, failure analysis and hack checks."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ptlab.analysis import categorize, hack_checks, primary_category
from ptlab.data import load_split
from ptlab.metrics import example_counts, paired_bootstrap, score
from ptlab.schema import KEYS

MARGIN_POINTS = 2.0
ARMS = {"base": "Base", "sft": "LoRA SFT", "grpo": "SFT + GRPO", "sftx": "SFT-extra (control)"}
SEEDS = (0, 1, 2)
FAILURE_SEED = 13
SENSITIVITY_RUN = "sft_e5_s0"


def mean(values):
    return sum(values) / len(values)


def verdict(sft_f1, grpo_f1, ci_lo, sft_valid, grpo_valid):
    delta = 100 * (mean(grpo_f1) - mean(sft_f1))
    conditions = {
        "delta_at_least_2_points": round(delta, 6) >= MARGIN_POINTS,
        "bootstrap_interval_above_zero": ci_lo > 0,
        "validity_not_lower": round(mean(grpo_valid) - mean(sft_valid), 9) >= 0,
    }
    return {"delta_points": round(delta, 2), "conditions": conditions, "pass": all(conditions.values())}


def runs_of(arm):
    return ["base"] if arm == "base" else [f"{arm}_s{s}" for s in SEEDS]


def read_preds(eval_dir, run, rows):
    lines = (eval_dir / f"{run}.preds.jsonl").read_text().split("\n")
    preds = [json.loads(x) for x in lines if x]
    assert [p["id"] for p in preds] == [r["id"] for r in rows], f"{run}: predictions do not line up with test"
    return [p["output"] for p in preds]


def summarise(out_dir):
    eval_dir = out_dir / "test"
    rows = load_split("test", allow_test=True)
    golds, texts = [r["gold"] for r in rows], [r["text"] for r in rows]
    outputs = {run: read_preds(eval_dir, run, rows) for arm in ARMS for run in runs_of(arm)}
    scores = {run: score(o, golds) for run, o in outputs.items()}

    def stat(runs, get):
        values = [get(scores[r]) for r in runs]
        return {"mean": mean(values), "min": min(values), "max": max(values), "per_seed": values}

    arms = {}
    for arm in ARMS:
        runs = runs_of(arm)
        arms[arm] = {
            "json_validity": stat(runs, lambda s: s["json_validity"]),
            "strict_validity": stat(runs, lambda s: s["strict_validity"]),
            "micro_f1": stat(runs, lambda s: s["micro"]["f1"]),
            "precision": stat(runs, lambda s: s["micro"]["precision"]),
            "recall": stat(runs, lambda s: s["micro"]["recall"]),
            **{f"f1_{k}": stat(runs, lambda s, k=k: s["per_type"][k]["f1"]) for k in KEYS},
        }

    per_example = {run: [example_counts(o, g) for o, g in zip(out, golds)] for run, out in outputs.items()}

    def interval(a, b):
        ra, rb = runs_of(a), runs_of(b)
        if len(ra) < len(rb):
            ra = ra * len(rb)
        res = paired_bootstrap([per_example[r] for r in ra], [per_example[r] for r in rb])
        return {k: round(100 * v, 2) for k, v in res.items()}

    comparisons = {
        "grpo_minus_sft": interval("sft", "grpo"),
        "sft_minus_base": interval("base", "sft"),
        "sftx_minus_sft": interval("sft", "sftx"),
        "grpo_minus_sftx": interval("sftx", "grpo"),
    }
    h1 = verdict(
        arms["sft"]["micro_f1"]["per_seed"],
        arms["grpo"]["micro_f1"]["per_seed"],
        comparisons["grpo_minus_sft"]["lo"],
        arms["sft"]["json_validity"]["per_seed"],
        arms["grpo"]["json_validity"]["per_seed"],
    )
    gain = 100 * (arms["sft"]["micro_f1"]["mean"] - arms["base"]["micro_f1"]["mean"])
    summary = {
        "test_examples": len(rows),
        "arms": arms,
        "comparisons_f1_points": comparisons,
        "H1_grpo_over_sft": h1,
        "H2_sft_over_base": {"delta_points": round(gain, 2), "pass": gain >= 10},
    }
    if (eval_dir / f"{SENSITIVITY_RUN}.preds.jsonl").exists():  # SPEC section 11
        longer = score(read_preds(eval_dir, SENSITIVITY_RUN, rows), golds)
        summary["sensitivity_sft_5_epochs_seed0"] = {
            "micro_f1": longer["micro"]["f1"],
            "json_validity": longer["json_validity"],
            "minus_sft_seed0_points": round(100 * (longer["micro"]["f1"] - scores["sft_s0"]["micro"]["f1"]), 2),
            "grpo_seed0_minus_this_points": round(100 * (scores["grpo_s0"]["micro"]["f1"] - longer["micro"]["f1"]), 2),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / "table.md").write_text(table(summary))

    failures, hacks = {}, {}
    for arm in ARMS:
        run = runs_of(arm)[0]
        errored = []
        for row, output in zip(rows, outputs[run]):
            errors = categorize(output, row["gold"], row["text"])
            if errors:
                errored.append({"id": row["id"], "category": primary_category(errors), "text": row["text"],
                                "gold": row["gold"], "output": output, "errors": errors})
        failures[arm] = {
            "run": run,
            "failed_examples": len(errored),
            "by_primary_category": dict(Counter(e["category"] for e in errored)),
            "by_error_item": dict(Counter(x["category"] for e in errored for x in e["errors"])),
            "hallucinated_not_in_input": sum(
                x["category"] == "hallucinated" and not x["in_text"] for e in errored for x in e["errors"]
            ),
            "sample": random.Random(FAILURE_SEED).sample(errored, min(10, len(errored))),
        }
        hacks[arm] = {r: hack_checks(outputs[r], golds, texts) for r in runs_of(arm)}
    (out_dir / "failures.json").write_text(json.dumps(failures, indent=1, ensure_ascii=False) + "\n")
    (out_dir / "reward_hacking.json").write_text(json.dumps(hacks, indent=1) + "\n")
    return summary


def table(summary):
    def cell(s):
        value = f"{100 * s['mean']:.2f}"
        return value if len(s["per_seed"]) == 1 else f"{value} ({100 * s['min']:.2f}–{100 * s['max']:.2f})"

    metrics = [("JSON validity %", "json_validity"), ("Strict validity %", "strict_validity"),
               ("Micro F1", "micro_f1"), ("Precision", "precision"), ("Recall", "recall")]
    metrics += [(f"F1 {k}", f"f1_{k}") for k in KEYS]
    lines = ["| metric | " + " | ".join(ARMS.values()) + " |", "|---" * (len(ARMS) + 1) + "|"]
    lines += [f"| {label} | " + " | ".join(cell(summary["arms"][a][key]) for a in ARMS) + " |"
              for label, key in metrics]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    s = summarise(Path(p.parse_args().out))
    print(table(s))
    print(json.dumps({k: s[k] for k in ("comparisons_f1_points", "H1_grpo_over_sft", "H2_sft_over_base")}, indent=1))
