# Decisions

Changes to the original brief and other choices worth a written reason.

| # | Decision | Reason |
|---|---|---|
| D1 | Python 3.12, not 3.11 | The env is a clone of an existing, working GPU env (torch 2.14.1+cu130, transformers 5.21). Cloning was offered by the project owner. Nothing here depends on 3.11. |
| D2 | cu130 build | Meets "cu128 or newer" and supports the RTX 5090 (sm_120). |
| D3 | Few-NERD, not CoNLL-2003 or WikiANN | Few-NERD states CC BY-SA 4.0 and is human-annotated. On Hugging Face, CoNLL-2003 lists `other` (Reuters text) and WikiANN lists `unknown`. Error examples are quoted in this public repo, so the licence matters. |
| D4 | Qwen2.5-1.5B-Instruct, not Qwen3-1.7B | No Instruct variant of Qwen3-1.7B was found on the Hub, and Qwen2.5 has a plain chat template with no thinking mode. |
| D5 | Markdown fence removed before parsing | Without it the base model could fail for wrapping alone, which would inflate the gain from SFT. Strict validity is reported too. |
| D6 | GRPO loss aggregation `dapo` (TRL default), not `grpo` | Plain per-sequence length averaging favours short completions when advantages are positive. Answer length tracks the number of entities here, so that bias would push precision against recall. Advantages are still GRPO's group-relative ones. |
| D7 | Added the SFT-extra control | Without it, a GRPO gain could be an extra-data gain. |
| D8 | Added a `wrong_span` error category | See SPEC.md section 9. |
| D9 | KL reference = merged SFT model | TRL computes the reference by disabling the active adapter. Merging SFT first makes "adapter off" mean SFT. |
| D10 | Gradient checkpointing in both stages; GRPO accumulates 8 micro-batches of 16 completions | Under the 75% VRAM cap, long batches ran out of memory in both stages (stored activations, about 2.4 MB per token here). Checkpointing recomputes them in the backward pass; 16 prompts and 8 completions per step are unchanged. |
| D11 | Constant learning rate for GRPO | SPEC fixes no schedule. The Trainer default decays linearly to zero, which would make the 200-step pilot unlike the first 200 steps of a 500-step run. |
| D12 | Checkpoint sampling defaults switched off | The pinned Qwen2.5 `generation_config.json` sets `repetition_penalty=1.1`, `top_k=20`, `top_p=0.8`. A repetition penalty punishes copying words from the input, which is the task. |

Note on clip epsilon: with one optimizer step per generated batch, TRL uses a
probability ratio of exactly 1, so the 0.2 clip in SPEC never activates. The update
is a policy gradient with a group-mean baseline, group-std scaling and a KL penalty.

| # | Decision | Reason |
|---|---|---|
| D13 | Added a 5-epoch SFT sensitivity run (seed 0) | The selected 3 epochs sit at the edge of the preregistered grid. See SPEC section 11. |
