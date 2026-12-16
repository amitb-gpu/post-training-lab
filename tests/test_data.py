"""SPEC section 3: entity extraction, frozen splits and leakage."""
import importlib.util
from pathlib import Path

import pytest

from helpers import gold
from ptlab.data import find_leakage, load_split, to_grpo_examples, to_sft_examples, training_rows
from ptlab.prompt import target_json

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"test": 5000, "val": 1000, "sft_train": 20000, "grpo_train": 5000}


def freeze_module():
    spec = importlib.util.spec_from_file_location("freeze", ROOT / "scripts" / "freeze_splits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_entities_split_on_fine_tag_and_are_unique():
    names = ["O", "person", "location"]
    row = {
        "id": "7",
        "tokens": ["Ann", "Bob", "met", "Ann", "in", "New", "York", "."],
        "fine_ner_tags": [1, 2, 0, 1, 0, 3, 3, 0],
        "ner_tags": [1, 1, 0, 1, 0, 2, 2, 0],
    }
    rec = freeze_module().to_record(row, "test", names)
    assert rec["gold"] == gold(persons=["Ann", "Bob"], locations=["New York"])
    assert rec["text"] == "Ann Bob met Ann in New York ."


def test_leakage_check_finds_text_overlap_across_ids():
    a = {"id": "train-1", "text": "The  Cat sat ."}
    b = {"id": "test-9", "text": "the cat sat ."}
    assert find_leakage({"sft_train": [a], "test": [b]})
    assert find_leakage({"sft_train": [a, a]})
    assert not find_leakage({"sft_train": [a], "test": [{"id": "test-2", "text": "A dog ."}]})


def test_test_split_needs_explicit_permission():
    with pytest.raises(PermissionError):
        load_split("test")


@pytest.mark.parametrize("name", list(SIZES))
def test_split_sizes_and_hashes(name):
    # load_split raises if the file on disk does not match the committed hash.
    assert len(load_split(name, allow_test=True)) == SIZES[name]


def test_frozen_splits_do_not_leak():
    splits = {name: load_split(name, allow_test=True) for name in SIZES}
    assert find_leakage(splits) == []


@pytest.mark.parametrize("stage", ["sft", "grpo", "sft_extra"])
def test_training_data_never_contains_eval_data(stage):
    rows = training_rows(stage)
    held_out = {"test": load_split("test", allow_test=True), "val": load_split("val")}
    held_ids = {r["id"] for part in held_out.values() for r in part}
    assert not held_ids & {r["id"] for r in rows}
    assert find_leakage({"train": rows, **held_out}) == []


def test_training_rows_per_stage():
    sft = {r["id"] for r in training_rows("sft")}
    grpo = {r["id"] for r in training_rows("grpo")}
    extra = {r["id"] for r in training_rows("sft_extra")}
    assert len(sft) == 20000 and len(grpo) == 5000
    assert not sft & grpo
    assert extra == sft | grpo


def test_example_formats():
    row = {"id": "x", "text": "Ada .", "gold": gold(persons=["Ada"])}
    sft = to_sft_examples([row])[0]
    assert [m["role"] for m in sft["prompt"]] == ["system", "user"]
    assert sft["prompt"][1]["content"] == "Ada ."
    assert sft["completion"] == [{"role": "assistant", "content": target_json(row["gold"])}]
    grpo = to_grpo_examples([row])[0]
    assert grpo["prompt"] == sft["prompt"] and grpo["gold_json"] == target_json(row["gold"])
    assert "gold" not in grpo["prompt"][0]["content"].lower()


def test_target_key_order():
    assert target_json(gold()) == '{"persons": [], "organizations": [], "locations": [], "misc": []}'
