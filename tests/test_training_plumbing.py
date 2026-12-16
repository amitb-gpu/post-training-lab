"""SPEC section 4, checked on a tiny random model on CPU."""
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from helpers import gold
from ptlab.data import to_grpo_examples, to_sft_examples
from ptlab.models import BASE_MODEL, BASE_REVISION, grpo_start_model, lora_config
from ptlab.prompt import target_json

ROWS = [{"id": str(i), "text": f"Ada {i} saw London .", "gold": gold(persons=["Ada"], locations=["London"])}
        for i in range(16)]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                      bos_token_id=151643, eos_token_id=151645, pad_token_id=151643)
    return Qwen2ForCausalLM(cfg)


def test_lora_config():
    c = lora_config(dropout=0.05)
    assert (c.r, c.lora_alpha, c.lora_dropout) == (16, 32, 0.05)
    assert set(c.target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_sft_loss_is_on_the_answer_only(tokenizer, tmp_path):
    from ptlab.train_sft import build_trainer

    trainer = build_trainer(tiny_model(), tokenizer, to_sft_examples(ROWS), tmp_path, epochs=1, seed=0, cpu=True)
    batch = next(iter(trainer.get_train_dataloader()))
    for labels in batch["labels"]:
        learned = tokenizer.decode(labels[labels != -100])
        assert learned.strip() == target_json(ROWS[0]["gold"]) + "<|im_end|>"


def test_grpo_reference_is_the_sft_model_not_the_base(tokenizer):
    from peft import get_peft_model

    ids = tokenizer("Ada saw London .", return_tensors="pt").input_ids
    base = tiny_model().eval()
    base_logits = base(ids).logits.detach().clone()
    sft = get_peft_model(base, lora_config(dropout=0.0)).eval()
    with torch.no_grad():
        for name, p in sft.named_parameters():
            if "lora_B" in name:
                p.add_(0.3)  # stands in for SFT training
        sft_logits = sft(ids).logits.clone()
    assert not torch.allclose(sft_logits, base_logits, atol=1e-4)

    policy = get_peft_model(grpo_start_model(sft), lora_config(dropout=0.0)).eval()
    with torch.no_grad(), policy.disable_adapter():
        reference_logits = policy(ids).logits
    assert torch.allclose(reference_logits, sft_logits, atol=1e-4)


def test_grpo_trainer_settings_and_one_step(tokenizer, tmp_path):
    from ptlab.train_grpo import build_trainer

    trainer = build_trainer(tiny_model(), tokenizer, to_grpo_examples(ROWS), tmp_path, lr=1e-5, steps=1, seed=0,
                            cpu=True, prompts_per_step=2, max_completion_length=8)
    a = trainer.args
    assert (a.num_generations, a.beta, a.temperature, a.epsilon, a.loss_type) == (8, 0.01, 1.0, 0.2, "dapo")
    assert a.scale_rewards == "group" and a.generation_batch_size == 2 * 8
    assert "ref" not in getattr(trainer.model, "peft_config", {})
    trainer.train()
    logged = {k for row in trainer.state.log_history for k in row}
    assert {"reward", "reward_std", "kl", "completions/mean_length"} <= logged


def test_model_sampling_defaults_are_neutralised(tokenizer):
    """Qwen ships repetition_penalty=1.05, which punishes copying input words and would leak into GRPO sampling."""
    from ptlab.models import neutralise_generation_defaults

    m = tiny_model()
    m.generation_config.repetition_penalty = 1.05
    m.generation_config.top_k = 20
    m.generation_config.top_p = 0.8
    neutralise_generation_defaults(m)
    g = m.generation_config
    assert (g.repetition_penalty, g.top_k, g.top_p, g.temperature) == (1.0, 0, 1.0, 1.0)
