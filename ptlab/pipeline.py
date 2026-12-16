"""Run the whole study in order. Finished steps are skipped, so it can be restarted.

Every choice (SFT epochs, GRPO learning rate) is made on val. The test split is read
only in the last stage, after all training is done.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from ptlab.report import summarise, table

EPOCH_CHOICES = (1, 2, 3)
GRPO_LR_CHOICES = (1e-5, 5e-5)
GRPO_STEPS = 500
PILOT_STEPS = 200
SEEDS = (0, 1, 2)
STAGES = ("sft", "grpo", "sftx", "test")
SENSITIVITY_EPOCHS = 5  # SPEC section 11


class Run:
    def __init__(self, out):
        self.out = Path(out)
        self.runs = Path("runs") / self.out.name

    def module(self, name, *args):
        cmd = [sys.executable, "-m", f"ptlab.{name}", *map(str, args)]
        print(time.strftime("%H:%M:%S"), " ".join(cmd[2:]), flush=True)
        subprocess.run(cmd, check=True)

    def adapter(self, name):
        return self.runs / name / "adapter"

    def train(self, name, module, *args):
        record = self.out / "train" / f"{name}.json"
        if not record.exists():
            self.module(module, *args, "--run-dir", self.runs / name, "--record", record)
        if not self.adapter(name).exists():
            sys.exit(f"{record} exists but {self.adapter(name)} is gone; delete the record to retrain")

    def evaluate(self, split, name, adapters, latency=False):
        result = self.out / split / f"{name}.json"
        if not result.exists():
            extra = ["--latency"] if latency else []
            self.module("evaluate", "--split", split, "--out", self.out / split / name,
                        "--adapters", *adapters, *extra)
        return json.loads(result.read_text())

    def selection(self):
        path = self.out / "selection.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def record_selection(self, key, value):
        data = {**self.selection(), key: value}
        (self.out / "selection.json").write_text(json.dumps(data, indent=1) + "\n")

    def sft(self):
        scores = {}
        for epochs in EPOCH_CHOICES:
            name = f"sft_e{epochs}_s0"
            self.train(name, "train_sft", "--stage", "sft", "--epochs", epochs, "--seed", 0)
            scores[epochs] = self.evaluate("val", name, [self.adapter(name)])["micro"]["f1"]
        best = max(EPOCH_CHOICES, key=lambda e: (scores[e], -e))
        self.record_selection("sft_epochs", {"chosen": best, "val_micro_f1": scores})
        for seed in SEEDS[1:]:
            name = f"sft_e{best}_s{seed}"
            self.train(name, "train_sft", "--stage", "sft", "--epochs", best, "--seed", seed)
            self.evaluate("val", name, [self.adapter(name)])

    def sft_name(self, seed):
        return f"sft_e{self.selection()['sft_epochs']['chosen']}_s{seed}"

    def grpo_args(self, seed, lr, steps):
        return ["--sft-adapter", self.adapter(self.sft_name(seed)), "--lr", lr, "--steps", steps, "--seed", seed]

    def grpo(self):
        scores = {}
        for lr in GRPO_LR_CHOICES:
            name = f"grpo_pilot_lr{lr:g}_s0"
            self.train(name, "train_grpo", *self.grpo_args(0, lr, PILOT_STEPS))
            adapters = [self.adapter(self.sft_name(0)), self.adapter(name)]
            scores[f"{lr:g}"] = self.evaluate("val", name, adapters)["micro"]["f1"]
        best = max(GRPO_LR_CHOICES, key=lambda lr: (scores[f"{lr:g}"], -lr))
        self.record_selection("grpo_lr", {"chosen": best, "val_micro_f1": scores})
        for seed in SEEDS:
            name = f"grpo_s{seed}"
            self.train(name, "train_grpo", *self.grpo_args(seed, best, GRPO_STEPS))
            self.evaluate("val", name, [self.adapter(self.sft_name(seed)), self.adapter(name)])

    def sftx(self):
        epochs = self.selection()["sft_epochs"]["chosen"]
        for seed in SEEDS:
            name = f"sftx_s{seed}"
            self.train(name, "train_sft", "--stage", "sft_extra", "--epochs", epochs, "--seed", seed)
            self.evaluate("val", name, [self.adapter(name)])
        name = f"sft_e{SENSITIVITY_EPOCHS}_s0"
        self.train(name, "train_sft", "--stage", "sft", "--epochs", SENSITIVITY_EPOCHS, "--seed", 0)
        self.evaluate("val", name, [self.adapter(name)])

    def test(self):
        self.evaluate("test", "base", [], latency=True)
        for seed in SEEDS:
            sft = self.adapter(self.sft_name(seed))
            self.evaluate("test", f"sft_s{seed}", [sft], latency=seed == 0)
            self.evaluate("test", f"grpo_s{seed}", [sft, self.adapter(f"grpo_s{seed}")], latency=seed == 0)
            self.evaluate("test", f"sftx_s{seed}", [self.adapter(f"sftx_s{seed}")], latency=seed == 0)
        name = f"sft_e{SENSITIVITY_EPOCHS}_s0"
        self.evaluate("test", name, [self.adapter(name)])
        print(table(summarise(self.out)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--until", choices=STAGES, default="test", help="stop after this stage")
    a = p.parse_args()
    run = Run(a.out)
    run.out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "scripts/freeze_splits.py"], check=True)
    for stage in STAGES[: STAGES.index(a.until) + 1]:
        getattr(run, stage)()
    print("done", a.until)


if __name__ == "__main__":
    main()
