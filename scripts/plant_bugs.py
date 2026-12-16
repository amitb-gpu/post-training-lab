"""Test the tests: plant one bug at a time in a copy of the repo and require the suite to fail.

Usage: python scripts/plant_bugs.py   (writes TEST_THE_TESTS.md)
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY = ["ptlab", "tests", "scripts", "data", "pytest.ini"]

# (description, file, correct code, buggy code)
BUGS = [
    ("F1 ignores entity type (matches across all types)", "ptlab/metrics.py",
     "    result = {}\n    for key in KEYS:\n        predicted = Counter(s.strip() for s in pred[key]) if pred else Counter()\n        truth = Counter({s.strip() for s in gold[key]})\n",
     "    result = {}\n    for key in KEYS:\n        predicted = Counter(s.strip() for k in KEYS for s in pred[k]) if pred else Counter()\n        truth = Counter({s.strip() for k in KEYS for s in gold[k]})\n"),
    ("Reward pays for invalid JSON", "ptlab/reward.py",
     "    if pred is None:\n        return 0.0\n",
     "    if pred is None:\n        return VALID_BONUS\n"),
    ("Test set leaks into training data", "ptlab/data.py",
     '    return [row for split in STAGE_SPLITS[stage] for row in load_split(split)]\n',
     '    return [row for split in STAGE_SPLITS[stage] for row in load_split(split)] + load_split("test", True)[:50]\n'),
    ("Duplicate predictions are not penalised", "ptlab/metrics.py",
     "        predicted = Counter(s.strip() for s in pred[key]) if pred else Counter()\n",
     "        predicted = Counter({s.strip() for s in pred[key]}) if pred else Counter()\n"),
    ("Schema validator accepts extra keys", "ptlab/schema.py",
     "set(obj) != set(KEYS)", "not set(KEYS) <= set(obj)"),
    ("Invalid outputs are dropped from recall instead of counting as misses", "ptlab/metrics.py",
     "        for key, values in counts(pred, gold).items():\n",
     "        for key, values in (counts(pred, gold) if pred else {}).items():\n"),
    ("Repeated JSON keys are silently accepted", "ptlab/schema.py",
     "object_pairs_hook=_no_repeated_keys, ", ""),
    ("Reward pays full marks for any valid JSON", "ptlab/reward.py",
     "    return VALID_BONUS + (1 - VALID_BONUS) * f1(*total_counts(pred, gold))\n",
     "    return 1.0\n"),
    ("Correct empty answer scores 0 instead of 1", "ptlab/metrics.py",
     "return 1.0 if total == 0 else", "return 0.0 if total == 0 else"),
    ("Parser fishes JSON out of surrounding chatter", "ptlab/schema.py",
     "    text = text.strip()\n",
     "    text = text.strip()\n    text = text[text.find('{'): text.rfind('}') + 1]\n"),
    ("Matching becomes case-insensitive", "ptlab/metrics.py",
     "Counter(s.strip() for s in pred[key])", "Counter(s.strip().lower() for s in pred[key])"),
    ("Leakage check compares ids, not sentence text", "ptlab/data.py",
     '            key = " ".join(row["text"].lower().split())\n', '            key = row["id"]\n'),
    ("Entity extraction ignores fine tags, merging neighbours", "scripts/freeze_splits.py",
     "while j < len(tokens) and fine[j] == fine[i]:", "while j < len(tokens) and fine[j] != 0:"),
    ("GRPO starts from the unmerged model, so the KL reference is the base model", "ptlab/models.py",
     "    return sft_model.merge_and_unload()\n", "    return sft_model.unload()\n"),
    ("SFT loss is computed on the prompt too", "ptlab/train_sft.py",
     "completion_only_loss=True", "completion_only_loss=False"),
    ("KL penalty switched off", "ptlab/train_grpo.py", '"beta": 0.01,', '"beta": 0.0,'),
    ("Bootstrap resamples the two models independently (unpaired)", "ptlab/metrics.py",
     "        deltas.append(mean_f1(new, weights) - mean_f1(base, weights))\n",
     "        deltas.append(mean_f1(new, weights) - mean_f1(base, weights[:, ::-1]))\n"),
    ("Verdict passes if any one condition holds", "ptlab/report.py",
     '"pass": all(conditions.values())', '"pass": any(conditions.values())'),
    ("Test split readable without permission", "ptlab/data.py",
     'if name == "test" and not allow_test:', "if False:"),
    ("Strict validity silently allows code fences", "ptlab/metrics.py",
     "parse_output(text, allow_fence=False)", "parse_output(text)"),
    ("Checkpoint's repetition penalty left on for evaluation", "ptlab/models.py",
     "g.repetition_penalty, g.top_k, g.top_p, g.temperature = 1.0, 0, 1.0, 1.0",
     "g.top_k, g.top_p, g.temperature = 0, 1.0, 1.0"),
]


def run_tests(tree):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "--ignore=tests/test_readme.py"], cwd=tree,
                          capture_output=True, text=True)


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "repo"
        for item in COPY:
            src = ROOT / item
            if src.is_dir():
                shutil.copytree(src, tree / item, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(src, tree / item)
        clean = run_tests(tree)
        if clean.returncode != 0:
            sys.exit("the unmodified copy fails:\n" + clean.stdout[-3000:])
        clean_line = clean.stdout.strip().splitlines()[-1]
        for number, (name, file, good, bad) in enumerate(BUGS, 1):
            path = tree / file
            original = path.read_text()
            assert original.count(good) == 1, f"bug {number}: expected exactly one match in {file}"
            path.write_text(original.replace(good, bad))
            result = run_tests(tree)
            path.write_text(original)
            failed = sorted({m.split("[")[0] for m in re.findall(r"^FAILED (\S+)", result.stdout, re.M)})
            caught = result.returncode == 1 and bool(failed)
            rows.append((number, name, file, caught, failed))
            print(f"{number:2d} {'CAUGHT' if caught else 'MISSED'} {name}", flush=True)
    caught = sum(r[3] for r in rows)
    lines = [
        "# Test the tests",
        "",
        "Each bug below was planted alone in a temporary copy of the repo, and the code tests were run",
        "(all of `tests/` except `test_readme.py`, which checks the documents against `results/`).",
        "Generated by `python scripts/plant_bugs.py`. The suite on the unmodified copy: "
        f"`{clean_line.split(' in ')[0]}`.",
        "",
        f"**Caught: {caught} of {len(rows)}.**",
        "",
        "| # | planted bug | file | caught | tests that failed (up to 3) |",
        "|---|---|---|---|---|",
    ]
    for number, name, file, ok, failed in rows:
        names = ", ".join(f"`{f.split('::')[-1]}`" for f in failed[:3]) + (" …" if len(failed) > 3 else "")
        lines.append(f"| {number} | {name} | `{file}` | {'yes' if ok else '**NO**'} | {names} |")
    (ROOT / "TEST_THE_TESTS.md").write_text("\n".join(lines) + "\n")
    print(f"caught {caught}/{len(rows)}")
    sys.exit(0 if caught == len(rows) else 1)


if __name__ == "__main__":
    main()
