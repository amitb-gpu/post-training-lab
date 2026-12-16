# Limitations: what this does not show

## Scope

- One small model (1.5B parameters), one dataset, one task, one GPU. Nothing here says how SFT or
  GRPO behave on other models, tasks or scales.
- Few-NERD text is Wikipedia, already split into tokens with spaces around punctuation. Performance
  on ordinary raw text was not measured.
- The base model was probably pretrained on Wikipedia text, possibly including these sentences.
  This was not checked.
- Scores are not comparable with published Few-NERD results: the task here is JSON extraction with
  eight coarse types folded into four, unique strings and exact string matching, on a 5,000-sentence
  sample of the official test split.

## How much the GRPO result can carry

- GRPO was tuned lightly: two learning rates, a 200-step pilot on one seed. Group size, KL
  coefficient, temperature, number of steps and the reward shape were not swept. A better-tuned
  GRPO might do more; that is untested.
- SFT was tuned lightly too: only the number of epochs. The chosen value was the largest in the
  grid. One extra 5-epoch run (one seed) scored lower.
- The clipping step of GRPO never activates in this setup (one update per batch), so this is not
  evidence about clipped, multi-update GRPO.
- By the end of training about 80% of prompts gave no learning signal. A harder training set or a
  higher temperature might change that; neither was tried.
- The 95% interval covers which test sentences were drawn. It does not cover seed-to-seed
  variation, which is shown only as the lowest and highest of three seeds.
- H1 failed against a 2-point bar chosen in advance. The measured +0.8 is consistent across three
  seeds; whether it is worth 51 minutes of GPU time depends on the use.

## Measurement

- Gold labels were not audited. Exact-match scoring counts a boundary or labelling disagreement as
  a full error. Some "extra entity" errors look like missing labels.
- The labels use IO tags, so two neighbouring entities of the same fine type are merged into one.
  Each entity string is counted once per sentence, however often it appears.
- The error categories are rules, not human judgement, and a sentence gets only one primary
  category.
- The reward-hacking checks look for specific, crude exploits. Finding none does not rule out
  subtler ones.
- Latency and throughput come from one run per model on a GPU that also drives a desktop.

## Reproducibility

- `reproduce.sh` has not been run from a fresh clone.
- Seeds are fixed, but GPU kernels are not fully deterministic, so re-runs will differ slightly.
