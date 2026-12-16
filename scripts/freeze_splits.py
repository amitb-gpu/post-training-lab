"""Build the frozen splits defined in SPEC.md section 3 and record their hashes.

First run writes data/manifest.json. Later runs rebuild the splits and fail if any
hash differs from the committed manifest.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET = "DFKI-SLT/few-nerd"
REVISION = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b"
SEED = 13
SIZES = {"test": 5000, "val": 1000, "sft_train": 20000, "grpo_train": 5000}
TYPE_MAP = {
    "person": "persons",
    "organization": "organizations",
    "location": "locations",
    "art": "misc",
    "building": "misc",
    "event": "misc",
    "other": "misc",
    "product": "misc",
}
KEYS = ["persons", "organizations", "locations", "misc"]


def normalize(text):
    return " ".join(text.lower().split())


def to_record(row, split, coarse_names):
    tokens, fine, coarse = row["tokens"], row["fine_ner_tags"], row["ner_tags"]
    gold = {k: [] for k in KEYS}
    i = 0
    while i < len(tokens):
        if fine[i] == 0:
            i += 1
            continue
        j = i
        while j < len(tokens) and fine[j] == fine[i]:
            j += 1
        key, span = TYPE_MAP[coarse_names[coarse[i]]], " ".join(tokens[i:j])
        if span not in gold[key]:
            gold[key].append(span)
        i = j
    return {"id": f"{split}-{row['id']}", "text": " ".join(tokens), "gold": gold}


def build():
    ds = load_dataset(DATASET, "supervised", revision=REVISION)
    coarse_names = ds["train"].features["ner_tags"].feature.names

    def unique_pool(split, taken):
        pool = []
        for row in ds[split]:
            key = normalize(" ".join(row["tokens"]))
            if key in taken:
                continue
            taken.add(key)
            pool.append(to_record(row, split, coarse_names))
        random.Random(SEED).shuffle(pool)
        return pool

    # Order matters: test claims its sentences first, then val, then train.
    taken = set()
    test_pool = unique_pool("test", taken)
    val_pool = unique_pool("validation", taken)
    train_pool = unique_pool("train", taken)
    n_sft, n_grpo = SIZES["sft_train"], SIZES["grpo_train"]
    return {
        "test": test_pool[: SIZES["test"]],
        "val": val_pool[: SIZES["val"]],
        "sft_train": train_pool[:n_sft],
        "grpo_train": train_pool[n_sft : n_sft + n_grpo],
    }


def main():
    splits = build()
    out_dir = ROOT / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": DATASET, "revision": REVISION, "license": "CC-BY-SA-4.0", "seed": SEED, "splits": {}}
    for name, rows in splits.items():
        blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
        (out_dir / f"{name}.jsonl").write_bytes(blob)
        manifest["splits"][name] = {"n": len(rows), "sha256": hashlib.sha256(blob).hexdigest()}
    path = ROOT / "data" / "manifest.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen["splits"] != manifest["splits"]:
            sys.exit(f"FROZEN SPLIT MISMATCH\nexpected {frozen['splits']}\ngot      {manifest['splits']}")
        print("splits match the frozen manifest")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        print("wrote new manifest")
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
