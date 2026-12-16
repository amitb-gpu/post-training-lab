import json
import time
from pathlib import Path

import torch

from ptlab.models import parameter_counts


def train_and_record(trainer, run_dir, record_path, settings):
    """Train, save the adapter, and write time, memory, parameter counts and the step log."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    params = parameter_counts(trainer.model)
    start = time.time()
    trainer.train()
    seconds = time.time() - start
    adapter = Path(run_dir) / "adapter"
    trainer.model.save_pretrained(adapter)
    cuda = torch.cuda.is_available()
    record = {
        "settings": settings,
        "train_seconds": round(seconds, 1),
        "peak_vram_gib_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "peak_vram_gib_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
        "trainable_parameters": params["trainable"],
        "total_parameters": params["total"],
        "optimizer_steps": trainer.state.global_step,
        "log": trainer.state.log_history,
    }
    record_path = Path(record_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    return adapter
