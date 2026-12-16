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
