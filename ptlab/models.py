"""Model loading and the settings both stages share (SPEC section 4)."""
import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
VRAM_FRACTION = 0.75


def cap_vram():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)


def lora_config(dropout):
    return LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout, target_modules=TARGET_MODULES, task_type="CAUSAL_LM")


def neutralise_generation_defaults(model):
    """Drop the sampling settings shipped with the checkpoint, so decoding is exactly what we ask for."""
    g = model.generation_config
    g.repetition_penalty, g.top_k, g.top_p, g.temperature = 1.0, 0, 1.0, 1.0
    return model


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tok.padding_side = "left"
    return tok


def load_model(adapters=()):
    """Base model in bf16 on the GPU, with any LoRA adapters merged in, in order."""
    cap_vram()
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    for path in adapters:
        model = PeftModel.from_pretrained(model, str(path)).merge_and_unload()
    return neutralise_generation_defaults(model)


def grpo_start_model(sft_model):
    """Merge the SFT adapter, so that 'new adapter off' during GRPO means the SFT model (the KL reference)."""
    return sft_model.merge_and_unload()


def parameter_counts(model):
    return {
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total": sum(p.numel() for p in model.parameters()),
    }
