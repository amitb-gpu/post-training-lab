"""Stage 1: LoRA SFT."""
import argparse

from datasets import Dataset
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from ptlab.data import to_sft_examples, training_rows
from ptlab.models import load_model, load_tokenizer, lora_config
from ptlab.train_common import train_and_record

SETTINGS = {"batch_size": 16, "learning_rate": 2e-4, "schedule": "cosine", "warmup": 0.05, "lora_dropout": 0.05}


def build_trainer(model, tokenizer, examples, output_dir, epochs, seed, cpu=False):
    set_seed(seed)
    args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=SETTINGS["batch_size"],
        learning_rate=SETTINGS["learning_rate"],
        lr_scheduler_type=SETTINGS["schedule"],
        warmup_steps=SETTINGS["warmup"],
        completion_only_loss=True,
        gradient_checkpointing=True,  # long batches overflow the VRAM cap without it
        max_length=None,
        bf16=not cpu,
        use_cpu=cpu,
        seed=seed,
        data_seed=seed,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        peft_config=lora_config(SETTINGS["lora_dropout"]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sft", "sft_extra"], required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--record", required=True)
    a = p.parse_args()
    examples = to_sft_examples(training_rows(a.stage))
    set_seed(a.seed)
    trainer = build_trainer(load_model(), load_tokenizer(), examples, a.run_dir, a.epochs, a.seed)
    settings = {**SETTINGS, "stage": a.stage, "epochs": a.epochs, "seed": a.seed, "examples": len(examples)}
    train_and_record(trainer, a.run_dir, a.record, settings)


if __name__ == "__main__":
    main()
