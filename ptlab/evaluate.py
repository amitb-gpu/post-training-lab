"""Greedy decoding and metrics for one model, on val or (once, at the end) test."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ptlab.data import load_split
from ptlab.metrics import score
from ptlab.models import load_model, load_tokenizer
from ptlab.prompt import build_messages

MAX_NEW_TOKENS = 256
BATCH_SIZE = 32


def generate(model, tokenizer, texts, batch_size):
    """Return (answers, new tokens per answer, seconds per batch)."""
    answers, lengths, seconds = [], [], []
    for start in range(0, len(texts), batch_size):
        prompts = [
            tokenizer.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True)
            for t in texts[start : start + batch_size]
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                 pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - t0)
        for row in ids[:, enc.input_ids.shape[1] :]:
            row = row.tolist()
            end = next((i for i, x in enumerate(row) if x in (tokenizer.eos_token_id, tokenizer.pad_token_id)), None)
            row = row if end is None else row[:end]
            lengths.append(len(row) + (end is not None))
            answers.append(tokenizer.decode(row, skip_special_tokens=True))
    return answers, lengths, seconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--adapters", nargs="*", default=[])
    p.add_argument("--out", required=True, help="output path without extension")
    p.add_argument("--latency", action="store_true", help="also time 200 val sentences at batch size 1")
    a = p.parse_args()

    rows = load_split(a.split, allow_test=a.split == "test")
    tokenizer = load_tokenizer()
    model = load_model(a.adapters).eval()
    torch.cuda.reset_peak_memory_stats()
    answers, lengths, seconds = generate(model, tokenizer, [r["text"] for r in rows], BATCH_SIZE)
    result = score(answers, [r["gold"] for r in rows])
    result["split"] = a.split
    result["generation"] = {
        "batch_size": BATCH_SIZE,
        "new_tokens": sum(lengths),
        "seconds": round(sum(seconds), 1),
        "tokens_per_second": round(sum(lengths) / sum(seconds), 1),
        "mean_new_tokens": round(float(np.mean(lengths)), 1),
        "peak_vram_gib_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    if a.latency:
        texts = [r["text"] for r in load_split("val")[:200]]
        generate(model, tokenizer, texts[:5], 1)  # warm-up
        _, lat_lengths, lat = generate(model, tokenizer, texts, 1)
        result["latency_batch1"] = {
            "n": len(lat),
            "mean_ms": round(1000 * float(np.mean(lat)), 1),
            "p50_ms": round(1000 * float(np.percentile(lat, 50)), 1),
            "p95_ms": round(1000 * float(np.percentile(lat, 95)), 1),
            "tokens_per_second": round(sum(lat_lengths) / sum(lat), 1),
        }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.preds.jsonl", "w") as f:
        for row, answer in zip(rows, answers):
            f.write(json.dumps({"id": row["id"], "output": answer}, ensure_ascii=False) + "\n")
    Path(f"{out}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{out.name}: validity {result['json_validity']:.4f}  micro F1 {result['micro']['f1']:.4f}")


if __name__ == "__main__":
    main()
