"""Frozen splits: loading, leakage check and training formats (SPEC section 3)."""
import hashlib
import json
from pathlib import Path

from ptlab.prompt import build_messages, target_json

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
MANIFEST = ROOT / "data" / "manifest.json"
STAGE_SPLITS = {"sft": ["sft_train"], "grpo": ["grpo_train"], "sft_extra": ["sft_train", "grpo_train"]}


def load_split(name, allow_test=False):
    if name == "test" and not allow_test:
        raise PermissionError("the test split is only for the final evaluation; pass allow_test=True")
    path = SPLIT_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python scripts/freeze_splits.py")
    blob = path.read_bytes()
    expected = json.loads(MANIFEST.read_text())["splits"][name]["sha256"]
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"{name}: file does not match the frozen hash")
    return [json.loads(line) for line in blob.decode().split("\n") if line]


def training_rows(stage):
    return [row for split in STAGE_SPLITS[stage] for row in load_split(split)]


def find_leakage(splits):
    """Sentences (ignoring case and spacing) that appear more than once, within or across splits."""
    seen, leaks = {}, []
    for name, rows in splits.items():
        for row in rows:
            key = " ".join(row["text"].lower().split())
            if key in seen:
                leaks.append((seen[key], (name, row["id"]), key))
            else:
                seen[key] = (name, row["id"])
    return leaks


def to_sft_examples(rows):
    return [
        {"prompt": build_messages(r["text"]), "completion": [{"role": "assistant", "content": target_json(r["gold"])}]}
        for r in rows
    ]


def to_grpo_examples(rows):
    return [{"prompt": build_messages(r["text"]), "gold_json": target_json(r["gold"])} for r in rows]
