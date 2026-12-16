# post-training-lab

A small, spec-first study of fine-tuning and reinforcement learning on one consumer GPU
(RTX 5090).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/tiles-dark.svg">
  <img alt="Headline numbers: micro F1 from 38 (base) to 79 (final), 99.97% valid JSON, 1.2% of weights trained, 1.2 hours of training" src="results/figures/tiles-light.svg">
</picture>

## In plain words

**What this is.** I took a small, free AI model and taught it one job: read a sentence and list
the people, organizations, places and other named things in it, in a tidy format that a program
can read.

**What I did.** Two rounds of training. In the first, the model studied 20,000 sentences with the
correct answers. In the second, it practised on 5,000 new sentences: it made 8 attempts at each,
a program scored every attempt against the answer key, and the model was nudged towards its
better attempts.

**What happened.** On 5,000 sentences it never trained on, scored out of 100 (a score that drops
both for missing things and for listing things that are not there):

| before training | after studying answers | after also practising |
|---|---|---|
| **38** | **78** | **79** |

**Did it meet the goal?** No. Before running anything I wrote down that the practice round had to
add at least 2 points to count as a success. It added 0.8. The gain was real, showing up in all
three repeat runs, but it was smaller than the bar I set.

**Why it matters.** Studying correct answers did almost all the work, in about 22 minutes of GPU
time. The fancier practice method took another 51 minutes for less than one point. When you have
correct answers, start with them, and measure before paying for the next step.

## Results

Test set: 5,000 sentences, used only for the final measurement. Trained models: mean of 3 random
seeds, with the lowest and highest in brackets. The base model gives the same answer every time,
so it ran once.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/f1-dark.svg">
  <img alt="Micro F1 on the test set: base 37.6, LoRA SFT 78.3, SFT + GRPO 79.1, SFT-extra control 78.5" src="results/figures/f1-light.svg">
</picture>

<!-- results-table:start (copied from results/table.md; checked by tests/test_readme.py) -->
| metric | Base | LoRA SFT | SFT + GRPO | SFT-extra (control) |
|---|---|---|---|---|
| JSON validity % | 97.26 | 99.99 (99.98–100.00) | 99.97 (99.94–100.00) | 99.99 (99.98–100.00) |
| Strict validity % | 97.26 | 99.99 (99.98–100.00) | 99.97 (99.94–100.00) | 99.99 (99.98–100.00) |
| Micro F1 | 37.59 | 78.27 (78.21–78.31) | 79.08 (78.84–79.28) | 78.52 (78.32–78.63) |
| Precision | 46.03 | 77.49 (77.33–77.63) | 78.73 (78.23–79.17) | 77.74 (77.67–77.81) |
| Recall | 31.76 | 79.07 (78.99–79.13) | 79.43 (79.06–79.80) | 79.32 (78.98–79.52) |
| F1 persons | 32.71 | 88.84 (88.60–88.96) | 88.86 (88.59–89.41) | 89.18 (88.95–89.32) |
| F1 organizations | 32.76 | 72.99 (72.91–73.05) | 73.57 (73.32–73.87) | 72.63 (72.38–72.93) |
| F1 locations | 53.27 | 83.01 (82.74–83.29) | 84.11 (83.64–84.57) | 83.26 (83.08–83.51) |
| F1 misc | 21.18 | 69.65 (69.42–69.95) | 70.80 (70.62–71.08) | 70.25 (70.12–70.49) |
<!-- results-table:end -->

*Precision: of what the model listed, how much was right. Recall: of what was there, how much it
found. F1 combines the two. "Micro" pools every entity of every type. "Strict" validity rejects
answers wrapped in a code fence.*

### The preregistered hypotheses

The bars were written in [SPEC.md](SPEC.md) and committed before any training code.

| hypothesis | required | measured | verdict |
|---|---|---|---|
| **H1:** GRPO beats SFT | gain of at least 2.0 points | +0.80 | **not met** |
| | 95% interval above zero | 0.50 to 1.10 | met |
| | JSON validity not lower | 99.97% vs 99.99% | **not met** |
| **H1 overall** | all three | | **FAIL** |
| **H2:** SFT beats base | gain of at least 10 points | +40.69 | **PASS** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/hypothesis-dark.svg">
  <img alt="GRPO over SFT: +0.80 points, short of the +2.0 pass line" src="results/figures/hypothesis-light.svg">
</picture>

The validity condition failed by a very small amount: 5 unreadable answers out of 15,000 for
SFT + GRPO against 1 for SFT. Three of the five were cut off at the 256-token answer limit on very
long lists (SFT's one failure was too); the other two dropped a closing quote mark. The rule said
"not lower", so it counts.

### Was the gain just from more data?

GRPO practised on 5,000 labelled sentences that SFT never saw. The control, **SFT-extra**, gives
those same sentences to plain SFT. It gained +0.25 points over SFT (interval −0.07 to 0.57, so not
clearly above zero), and SFT + GRPO stayed +0.56 ahead of it (0.19 to 0.92). Most of GRPO's small
edge is therefore not explained by the extra data.

### Was the SFT baseline under-trained?

A weak baseline would flatter GRPO. The number of SFT epochs was picked from {1, 2, 3} on
validation data, and 3 was the largest option, so I added a 5-epoch run before starting GRPO. It
scored 77.2 on test against 78.3 for 3 epochs at the same seed. Longer SFT did not close the gap.

### By entity type

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/per_type-dark.svg">
  <img alt="F1 by entity type for the four models" src="results/figures/per_type-light.svg">
</picture>

Names of people are the easiest (89). "misc" (works, events, products and so on) is the hardest
(70), and organizations are next (73). GRPO's gains are in organizations, locations and misc.

## What goes wrong

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/errors-dark.svg">
  <img alt="Error counts by category for each model" src="results/figures/errors-light.svg">
</picture>

Ten real examples per model, each with its category, are in
[results/FAILURES.md](results/FAILURES.md). Typical ones after training:

- **Boundaries:** `Africa` instead of `South Africa`; `CRT` instead of `CRT display`.
- **Types:** `MTV News` listed as an organization where the labels say misc.
- **Extra entities:** most are strings that really are in the sentence but are not in the labels.
  Only 20 (SFT) and 15 (SFT + GRPO) predicted strings on seed 0 do not appear in the input at all.
  Some "extras" look like gaps in the labels; that is my reading, not something I measured.

Compared with SFT, the GRPO model (seed 0) made fewer extra, wrong-type and boundary errors and
missed somewhat more (1,029 against
938).

## Reward hacking check

The policy could raise its score without doing the job better: answer with empty lists, repeat
entities, or list everything. These are the mechanical checks, mean over seeds, on the test set:

| check | Base | LoRA SFT | SFT + GRPO |
|---|---|---|---|
| reward paid with nothing right (format bonus only) | 2,287 | 451 | 447 |
| reward ≥ 0.8 but not exactly right | 291 | 584 | 589 |
| predicted strings not in the input | 597 | 20 | 16 |
| repeated predictions | 52 | 9 | 5 |
| share of all-empty answers (labels: 13.7%) | 18.8% | 12.9% | 12.4% |
| entities per answer | 1.80 | 2.59 | 2.57 |

**No sign that GRPO gamed the reward:** none of these got materially worse, and precision and
recall both rose. Two things worth knowing about the reward itself:

- About 450 sentences (9%) earn the 0.2 format bonus while getting nothing right. That floor is in
  the reward design; GRPO did not exploit it more than SFT.
- "High reward but not exactly right" is partial credit working as written. Example: all of
  `Thomas Keller`, `Michael Ruhlman`, `Susie Heller`, `Deborah Jones` correct, but
  `French Laundry Cookbook` without the leading "The": reward 0.87.

## Inside GRPO

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/grpo_curves-dark.svg">
  <img alt="GRPO training curves: reward, KL, answer length and share of prompts with no signal" src="results/figures/grpo_curves-light.svg">
</picture>

- Reward on training prompts rose from about 0.79 to 0.83.
- KL distance from the SFT model stayed small (about 0.01), and answer length stayed near 30 tokens.
- **The signal dried up.** GRPO learns only from differences between its 8 attempts. The share of
  prompts where all 8 scored the same grew from about 38% to 80%, and the model's entropy
  (randomness) fell. By the end, most prompts taught it nothing. This is a likely reason the gain
  is small, though I did not run an experiment to prove it.

## How it works

```mermaid
flowchart LR
  D[Few-NERD sentences] --> S1[sft_train 20,000]
  D --> S2[grpo_train 5,000]
  D --> V[val 1,000: pick settings]
  D --> T[test 5,000: measured once]
  B[Qwen2.5-1.5B-Instruct] --> SFT[Stage 1: LoRA SFT]
  S1 --> SFT
  SFT --> M[merge adapter]
  M --> G[Stage 2: GRPO, new LoRA adapter]
  S2 --> G
  R[reward: valid JSON + F1] --> G
  G --> E[evaluate base, SFT, SFT+GRPO]
  T --> E
```

| | setting |
|---|---|
| base model | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0), pinned revision, bf16 |
| data | [Few-NERD](https://ningding97.github.io/fewnerd/) supervised (CC BY-SA 4.0); splits frozen with hashes in `data/manifest.json` |
| LoRA | rank 16, alpha 32, on q/k/v/o and gate/up/down projections; **18,464,768** of 1,562,179,072 parameters trainable (1.2%) |
| SFT | loss on the answer only; learning rate 2e-4, cosine with 5% warm-up; batch 16; dropout 0.05; 3 epochs (val F1 76.9 / 77.5 / 78.2 for 1 / 2 / 3) |
| GRPO | group of 8, 16 prompts per step, 500 steps, temperature 1.0, max 256 tokens, KL coefficient 0.01, learning rate 1e-5 (pilot: 78.9 vs 78.6 val F1 for 5e-5), `dapo` loss, advantages scaled by group std |
| reward | `0` if the JSON is invalid, else `0.2 + 0.8 × F1` for that sentence |
| evaluation | greedy decoding, same prompt for every model |

One detail that matters for honesty: with one optimizer step per batch, TRL's probability ratio is
exactly 1, so GRPO's clipping (ε = 0.2) never activates. What ran is a policy gradient with a
group-mean baseline and a KL penalty.

## Cost

RTX 5090, per seed. Times are training only.

| | training time | peak VRAM (training) |
|---|---|---|
| SFT, 3 epochs | 22 min | 6.8 GiB |
| SFT-extra, 3 epochs | 27 min | 6.8 GiB |
| GRPO, 500 steps | 51 min | 8.8 GiB |

| inference (seed 0) | Base | LoRA SFT | SFT + GRPO |
|---|---|---|---|
| tokens/sec, batch of 32 | 553 | 700 | 685 |
| tokens/sec, one at a time | 63 | 66 | 65 |
| latency per sentence, mean / p95 | 432 / 836 ms | 458 / 735 ms | 458 / 810 ms |

Inference used 3.9 GiB at most. Latency is measured on 200 validation sentences, on a GPU that
also drives the desktop. All training runs behind this README, including the setting choices,
add up to about 6.6 GPU-hours.

## Reproduce

```bash
bash reproduce.sh
```

This builds a local conda environment, runs a GPU check and the tests, rebuilds the data splits
and checks their hashes, then trains and evaluates everything into `repro/`. It needs conda, an
NVIDIA GPU with about 24 GB free and a driver new enough for CUDA 13.0. `bash reproduce.sh --check`
stops after the tests. The results here were produced in an existing environment with the same
pinned versions ([ENVIRONMENT.md](ENVIRONMENT.md)); **setting up from a fresh clone has not been
tested.** GPU training is not bit-for-bit repeatable, so expect small differences.

## How I kept myself honest

1. [SPEC.md](SPEC.md) with the pass/fail bars, committed before any training code.
2. Tests written from the spec before the code.
3. The tests tested: 21 deliberately planted bugs, 21 caught ([TEST_THE_TESTS.md](TEST_THE_TESTS.md)).
4. Settings chosen on validation data only; test used for the final measurement.
5. Every change from the brief written down with a reason ([DECISIONS.md](DECISIONS.md)).

## Why this repo exists

I'm an engineering manager closing a hands-on gap in fine-tuning and reinforcement-learning
post-training. The point is to understand why each step works, not to show that a script ran.
[LEARNING.md](LEARNING.md) explains LoRA, SFT, GRPO, the KL penalty and reward hacking, with ten
interview questions.

## Limitations

One small model, one dataset, one task, one GPU, and light tuning. A null-ish GRPO result here says
little about GRPO elsewhere. Full list: [LIMITATIONS.md](LIMITATIONS.md).

## License

The code and documents are [MIT licensed](LICENSE). Sentences and labels quoted from Few-NERD in
`results/` and in this README remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
the Qwen base model is Apache-2.0 and is not included here.
