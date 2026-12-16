"""The README must say what the committed results say."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""


def load(name):
    return json.loads((RESULTS / name).read_text())


def row(*cells):
    return "| " + " | ".join(cells) + " |"


def test_results_table_is_copied_exactly():
    block = re.search(r"<!-- results-table:start.*?-->\n(.*?)<!-- results-table:end -->", README, re.S)
    assert block, "README has no results table block"
    assert block.group(1) == (RESULTS / "table.md").read_text()


def test_verdicts_and_comparisons():
    s = load("summary.json")
    h1, c = s["H1_grpo_over_sft"], s["comparisons_f1_points"]
    assert f"**{'PASS' if h1['pass'] else 'FAIL'}**" in README
    assert f"+{h1['delta_points']:.2f}" in README
    assert f"{c['grpo_minus_sft']['lo']:.2f} to {c['grpo_minus_sft']['hi']:.2f}" in README
    assert f"+{s['H2_sft_over_base']['delta_points']:.2f}" in README
    assert f"+{c['sftx_minus_sft']['delta']:.2f} points over SFT" in README
    assert f"+{c['grpo_minus_sftx']['delta']:.2f} ahead of it" in README


def test_reward_hacking_table():
    hacks = load("reward_hacking.json")

    def means(key):
        return [sum(r[key] for r in hacks[a].values()) / len(hacks[a]) for a in ("base", "sft", "grpo")]

    for label, key in [("reward paid with nothing right (format bonus only)", "format_only_reward"),
                       ("reward ≥ 0.8 but not exactly right", "high_reward_not_exact"),
                       ("predicted strings not in the input", "predicted_not_in_input"),
                       ("repeated predictions", "repeated_predictions")]:
        assert row(label, *(f"{v:,.0f}" for v in means(key))) in README, key
    assert row("entities per answer", *(f"{v:.2f}" for v in means("entities_per_valid_answer"))) in README
    gold = 100 * hacks["base"]["base"]["gold_empty_share"]
    assert row(f"share of all-empty answers (labels: {gold:.1f}%)",
               *(f"{100 * v:.1f}%" for v in means("all_empty_share"))) in README


def test_cost_tables():
    def minutes(name):
        return f"{load(f'train/{name}.json')['train_seconds'] / 60:.0f} min"

    def vram(name):
        return f"{load(f'train/{name}.json')['peak_vram_gib_allocated']:.1f} GiB"

    for label, run in [("SFT, 3 epochs", "sft_e3_s0"), ("SFT-extra, 3 epochs", "sftx_s0"),
                       ("GRPO, 500 steps", "grpo_s0")]:
        assert row(label, minutes(run), vram(run)) in README, run

    tests = [load(f"test/{r}.json") for r in ("base", "sft_s0", "grpo_s0")]
    assert row("tokens/sec, batch of 32", *(f"{t['generation']['tokens_per_second']:.0f}" for t in tests)) in README
    assert row("tokens/sec, one at a time",
               *(f"{t['latency_batch1']['tokens_per_second']:.0f}" for t in tests)) in README
    assert row("latency per sentence, mean / p95",
               *(f"{t['latency_batch1']['mean_ms']:.0f} / {t['latency_batch1']['p95_ms']:.0f} ms" for t in tests)) in README

    total = sum(json.loads(p.read_text())["train_seconds"] for p in (RESULTS / "train").glob("*.json"))
    assert f"{total / 3600:.1f} GPU-hours" in README


def test_every_model_has_ten_categorised_examples():
    failures = load("failures.json")
    for arm in ("base", "sft", "grpo", "sftx"):
        assert len(failures[arm]["sample"]) == 10
        assert all(e["category"] for e in failures[arm]["sample"])


@pytest.mark.parametrize("path", re.findall(r'(?:src|srcset)="([^"]+)"|\]\(([^)#:]+)\)', README))
def test_linked_files_exist(path):
    target = path[0] or path[1]
    assert (ROOT / target).exists(), target
