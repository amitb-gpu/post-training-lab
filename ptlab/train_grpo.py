"""Stage 2: GRPO on top of the SFT model."""
import argparse

from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from ptlab.data import to_grpo_examples, training_rows
from ptlab.models import (
    grpo_start_model,
    load_model,
    load_tokenizer,
    lora_config,
    neutralise_generation_defaults,
)
from ptlab.reward import reward_func
from ptlab.train_common import train_and_record

SETTINGS = {
    "num_generations": 8,
    "prompts_per_step": 16,
    "accumulation_steps": 8,  # memory: logits are batch x length x 152k vocabulary
    "temperature": 1.0,
    "max_completion_length": 256,
    "epsilon": 0.2,
    "beta": 0.01,
    "loss_type": "dapo",
    "scale_rewards": "group",
    "schedule": "constant",
    "lora_dropout": 0.0,
}


def build_trainer(model, tokenizer, examples, output_dir, lr, steps, seed, cpu=False,
                  prompts_per_step=SETTINGS["prompts_per_step"],
                  max_completion_length=SETTINGS["max_completion_length"]):
    set_seed(seed)
    batch = prompts_per_step * SETTINGS["num_generations"]
    args = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=steps,
        learning_rate=lr,
        lr_scheduler_type=SETTINGS["schedule"],
        per_device_train_batch_size=batch // SETTINGS["accumulation_steps"],
        gradient_accumulation_steps=SETTINGS["accumulation_steps"],
        generation_batch_size=batch,
        num_generations=SETTINGS["num_generations"],
        temperature=SETTINGS["temperature"],
        max_completion_length=max_completion_length,
        epsilon=SETTINGS["epsilon"],
        beta=SETTINGS["beta"],
        loss_type=SETTINGS["loss_type"],
        scale_rewards=SETTINGS["scale_rewards"],
        gradient_checkpointing=True,
        bf16=not cpu,
        use_cpu=cpu,
        seed=seed,
        data_seed=seed,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    return GRPOTrainer(
        model=neutralise_generation_defaults(model),
        args=args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        reward_funcs=reward_func,
        peft_config=lora_config(SETTINGS["lora_dropout"]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sft-adapter", required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--record", required=True)
    a = p.parse_args()
    examples = to_grpo_examples(training_rows("grpo"))
    set_seed(a.seed)
    from peft import PeftModel

    model = grpo_start_model(PeftModel.from_pretrained(load_model(), a.sft_adapter))
    trainer = build_trainer(model, load_tokenizer(), examples, a.run_dir, a.lr, a.steps, a.seed)
    settings = {**SETTINGS, "stage": "grpo", "learning_rate": a.lr, "steps": a.steps, "seed": a.seed,
                "prompts": len(examples)}
    train_and_record(trainer, a.run_dir, a.record, settings)


if __name__ == "__main__":
    main()
