# SPEC: post-training-lab

Written and committed before any training code. Changes after the first commit are
listed in section 11 and in DECISIONS.md.

## 1. Question

On one consumer GPU, does a small instruct model get better at structured entity
extraction with (1) supervised fine-tuning with LoRA, and then (2) reinforcement
learning with GRPO on a verifiable reward?

## 2. Task

Input: one English sentence. Output: one JSON object and nothing else.

```json
{"persons": [], "organizations": [], "locations": [], "misc": []}
```

Schema rules:

- A JSON object with exactly these four keys. Missing or extra keys are invalid.
- Each value is a list of strings. Each string is non-empty after trimming.
- Repeated keys in the object are invalid. `NaN` and `Infinity` are invalid.
- Entity strings are copied from the input. The input is Few-NERD's tokens joined by
  single spaces, so punctuation is space-separated.

One leniency: if the whole output is a single Markdown code fence (with or without
the `json` tag), the fence is removed before parsing. Text before or after the JSON
is invalid. "Strict validity" (no fence removal) is reported as a second number.

The same system prompt and user message are used for all models (`ptlab/prompt.py`):

> System: You extract named entities from text. Reply with only a JSON object with
> exactly these four keys: "persons", "organizations", "locations", "misc". Each
> value is a list of strings copied exactly from the text. "misc" covers other named
> entities: works of art, buildings and facilities, events, products, and other named
> things such as languages, awards, laws, diseases and currencies. Use an empty list
> when there are none.
>
> User: *the sentence*

## 3. Data

- Dataset: `DFKI-SLT/few-nerd`, `supervised` config, revision
  `205f3e9c9f3577ea2561d43f2f62dc249ab92d5b`. Licence: CC BY-SA 4.0. Source text is
  English Wikipedia; labels are human-annotated (Ding et al., ACL 2021).
- Type mapping: person → persons, organization → organizations, location →
  locations; art, building, event, other, product → misc.
- Few-NERD uses IO tags. An entity is a maximal run of tokens with the same
  fine-grained tag. The entity string is those tokens joined by spaces.
- The gold list for each type holds unique strings.

Splits (`scripts/freeze_splits.py`, seed 13):

1. Sentences are compared after lower-casing and collapsing whitespace.
2. `test` is drawn from the official test split, `val` from the official validation
   split, `sft_train` and `grpo_train` from the official train split.
3. A sentence appears at most once across all four splits. Test claims sentences
   first, then val, then train. This matters: the official splits share sentences.
4. `sft_train` and `grpo_train` are disjoint, so GRPO does not practise on sentences
   the SFT model has already memorised.

| split | n | sha256 |
|---|---|---|
| test | 5000 | `54e70d57dc092cb706af8733f3c6545a23cdaf45d79cfd38949b413a7bbc005a` |
| val | 1000 | `72cc4c131dc5f2dff9f3be9c44ccf10f2f13c354b431ec5b66cc43c941a2d620` |
| sft_train | 20000 | `34eaaeb6d40a5bdb51d2e79c2f0320703f1d5c49a4fd6b6a0acc7f637c559cb4` |
| grpo_train | 5000 | `2d4741672f0e09bee57906533ce0e9b5b2aad119d12d9ff2e4c336bb45094625` |

**Test-set rule.** `test` is used once, for the final evaluation, after every
training run and every setting has been fixed. All choices are made on `val`.

## 4. Models and training

Base model: `Qwen/Qwen2.5-1.5B-Instruct`, revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache-2.0). bf16.

LoRA (both stages): rank 16, alpha 32, on `q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj`.

### Stage 1: SFT

TRL `SFTTrainer` on `sft_train`, loss on the answer tokens only (including the
end-of-turn token). Target: gold JSON with keys in the order above. LoRA dropout
0.05, learning rate 2e-4, cosine schedule with 5% warm-up, batch size 16.

Epochs: chosen from {1, 2, 3} by `val` micro F1 on seed 0 (ties go to fewer), then
fixed for seeds 0, 1, 2. The SFT baseline must be tuned before GRPO is measured
against it, so that GRPO is not credited for fixing an under-trained model.

### Stage 2: GRPO

Start from the SFT model of the same seed with its adapter merged, then add a fresh
LoRA adapter. The KL reference is therefore the SFT model, not the base model.

TRL `GRPOTrainer` on `grpo_train`: 8 completions per prompt, 16 prompts per step,
500 steps, temperature 1.0, max completion length 256 (the longest gold answer in a
20,000-sentence sample was 231 tokens), clip epsilon 0.2, KL coefficient 0.01,
advantages scaled by group standard deviation, loss aggregation `dapo` (TRL's
default; see DECISIONS.md), LoRA dropout 0.

Learning rate: chosen from {1e-5, 5e-5} by a 200-step pilot on seed 0, scored by
`val` micro F1, then fixed. The final model is the one at step 500. No early
stopping and no checkpoint picking.

Logged every step: reward mean and standard deviation, KL, completion length.

### Control: SFT-extra (descriptive)

GRPO sees 5,000 labelled sentences that SFT does not. To separate "reinforcement
learning helped" from "more labelled data helped", SFT-extra trains on `sft_train` +
`grpo_train` with plain SFT, same settings, seeds 0, 1, 2.

## 5. Reward

For one completion with gold answer G:

```
if the output is invalid (section 2):   reward = 0
else:                                   reward = 0.2 + 0.8 * F1_example
F1_example = 2*TP / (2*TP + FP + FN);   1.0 if TP = FP = FN = 0
```

The reward is computed by the same parser and matcher as the metrics. A valid answer
with all-empty lists for a sentence that has entities earns 0.2. An empty string
earns 0.

## 6. Metrics

Matching is exact and case-sensitive after trimming surrounding whitespace, within
one type. For each type, each gold string can be matched once; a repeated prediction
counts as a false positive. An invalid output predicts nothing, so all its gold
entities are false negatives.

- **JSON validity rate** (with fence removal) and strict validity rate.
- **Micro F1**: TP, FP, FN summed over all examples and types.
- **Per-type F1**, precision and recall. A type with TP = FP = FN = 0 scores 1.0.
- Cost: training time, peak VRAM, generation tokens/sec, and latency per example at
  batch size 1 (measured on 200 `val` sentences).

Evaluation is greedy decoding. Trained models use seeds 0, 1, 2; report the mean and
the min–max range. The base model is deterministic under greedy decoding, so it is
evaluated once.

## 7. Preregistered hypotheses

**H1 (primary).** GRPO improves on SFT. PASS only if all three hold on `test`:

1. mean over seeds of (micro F1 of SFT+GRPO − micro F1 of SFT), paired by seed, is
   at least **2.0 points**;
2. the lower end of the 95% paired bootstrap interval for that difference (10,000
   resamples of test sentences, averaging over seeds inside each resample) is above 0;
3. mean JSON validity of SFT+GRPO is not below that of SFT.

Anything else is FAIL. The interval covers test-sentence sampling only, not
seed-to-seed variation, which the min–max range shows.

**H2 (secondary).** SFT improves mean micro F1 over base by at least **10 points**.

**SFT-extra** has no pass/fail. It is reported next to H1.

## 8. Baselines

Base instruct model (zero-shot, same prompt), then SFT, then SFT+GRPO; SFT-extra as
the control.

## 9. Failure analysis and reward-hacking check

Both are mechanical: rules in code, no human judgement in the labels.

Each unmatched item gets one category, and each failed example takes the first that
applies: `broken_json`; `wrong_type` (the string is a gold entity of another type);
`wrong_span` (the string overlaps a gold entity of the same type without matching);
`hallucinated` (any other unmatched prediction, flagged by whether the string occurs
in the input); `missed` (a gold entity nothing accounts for). `wrong_span` is added
to the four categories in the brief because boundary errors would otherwise be
mislabelled as inventions.

For the seed-0 run of each model: 10 failed `test` examples, drawn at random with
seed 13, plus category counts over all failures.

Reward-hacking checks, per model: completions that earn reward for format alone
(reward > 0 and F1 = 0); completions with reward ≥ 0.8 that are not exactly right;
predicted strings absent from the input; repeated predictions; share of all-empty
answers against the share of all-empty gold; entities per answer; precision and
recall, to see whether GRPO traded one for the other.

## 10. Compute budget

One RTX 5090 (32 GB), WSL2. Each training run under 1 hour. PyTorch is capped at 75%
of VRAM because the card also drives the desktop. About 10 training runs plus the
pilot.

## 11. Changes after first commit

**2026-12-15, after SFT selection, before any GRPO pilot or run.** The chosen epoch
count (3) is the top of the {1, 2, 3} grid and `val` micro F1 was still rising (76.9,
77.5, 78.2), so the SFT baseline may be under-trained. The baseline and H1 are
unchanged. Added: one descriptive run, SFT with 5 epochs at seed 0, evaluated on
`val` and `test`. If it reaches the SFT+GRPO score, a GRPO gain cannot be called an
advantage over supervised training.
