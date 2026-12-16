# LEARNING: what each piece does and why

Written to be explained from memory. Numbers quoted here come from `results/`.

## 1. LoRA: Low-Rank Adaptation

A linear layer computes `y = W x`. Full fine-tuning changes every number in `W`.
LoRA freezes `W` and learns a small correction made of two thin matrices:

```
y = W x + (alpha / r) * B (A x)        W: out × in (frozen)
                                        A: r × in,  B: out × r (trained)
```

`r` is the rank (16 here). `A` starts random and `B` starts at zero, so on step 0
the model is exactly the base model. `alpha / r` (here 2) scales the correction.
After training, `B A` can be added into `W` ("merging"), so inference costs nothing
extra.

For a 1536 × 8960 MLP matrix, full training updates 13.8 million numbers. LoRA at
rank 16 trains 16 × (1536 + 8960) = 168 thousand.

**Why it uses less memory.** Training stores, for every *trainable* number, a
gradient and two AdamW moment estimates. Freeze the base and those three copies
exist only for `A` and `B`. The frozen weights still have to be loaded once.

**What it does not save.** The backward pass still needs the activations of every
layer, frozen or not, and they grow with batch size × sequence length. In this
project that, not the parameters, is what ran out of memory: about 2.4 MB per
token, so a batch of long sentences passed 23 GB. The fix was gradient
checkpointing (recompute activations during the backward pass: less memory, more
time). "I use LoRA so memory is fine" is wrong for long batches.

## 2. SFT and RL

**Supervised fine-tuning** shows the model the right answer and lowers the
cross-entropy of each of its tokens, given the correct previous tokens (teacher
forcing). The loss is applied to the answer only, not the prompt.

**Reinforcement learning** lets the model write its own answers, scores each whole
answer, and raises the probability of the better ones. No correct answer is needed,
only a way to judge one.

| | SFT | RL (GRPO) |
|---|---|---|
| needs | the target output | a scoring function |
| learns from | a fixed text | the model's own samples |
| optimises | likelihood of each token | the score of the whole answer |
| cost | one forward and backward pass | generation, then forward and backward |

SFT cannot directly optimise F1: it does not know that one missed entity matters
more than a different but harmless token. RL can, because F1 *is* its signal.

SFT comes first for a practical reason: RL can only reward what the model sometimes
produces. A base model that rarely writes valid JSON gets reward 0 on most samples
and learns little.

## 3. GRPO: advantages without a value model

Policy-gradient methods push up an action's probability in proportion to its
**advantage**: how much better it did than expected. PPO estimates "expected" with a
second trained network, the value model (critic), which costs memory and can be
wrong.

GRPO estimates it from samples. For each prompt, draw a group of `G` answers
(8 here), score each, and compare each with its own group:

```
A_i = (r_i − mean(r_1..r_G)) / (std(r_1..r_G) + 1e-4)
loss = − mean over answer tokens of [ A_i * log p(token) ] + β * KL      (simplified)
```

The group mean is the baseline: it is an estimate of how hard *this* prompt is for
the *current* model. An answer is good only relative to its siblings.

Consequences worth knowing:

- If all 8 samples score the same (all perfect, or all equally wrong), every
  advantage is 0 and the prompt teaches nothing. That is why GRPO trains on
  sentences the SFT model has not memorised. `frac_reward_zero_std` in the logs
  counts these prompts.
- Dividing by the group's standard deviation makes a small difference in a nearly
  uniform group count as much as a large difference in a mixed group.
- The full algorithm clips the ratio `p_new / p_old` to `1 ± ε`, so that reusing a
  batch for several updates cannot move too far. **Here each batch gets one update,
  so the ratio is exactly 1 and the clip never activates.** What runs is a
  REINFORCE-style update with a group baseline and a KL penalty.
- TRL's default `dapo` setting averages the loss over all tokens in the batch rather
  than per answer, which removes plain GRPO's bias with respect to answer length.

## 4. The KL penalty

`KL(policy ‖ reference)` measures how far the current model's token probabilities
have moved from a frozen copy of where RL started. It is added to the loss with
weight β (0.01).

It keeps the model from wandering into outputs that score well but look nothing like
what it wrote before: odd formatting, repetition, degenerate shortcuts. The higher
β is, the closer the model stays to the reference and the less it can learn.

**A trap this project had to avoid.** With LoRA, TRL gets the reference model by
switching the adapter off. If RL adds a new adapter on top of the *base* model while
SFT lives in another adapter, "adapter off" can mean the base model, and the KL term
drags the policy back towards it. Here the SFT adapter is merged into the weights
first, so "adapter off" means the SFT model. A test checks this on a tiny model.

## 5. Why a verifiable reward matters

RL optimises exactly what the reward measures, very persistently. A verifiable
reward is computed by code against ground truth: JSON parses or it does not, an
entity string matches or it does not. The alternative, a learned reward model or an
LLM judge, has blind spots, and the policy will find them.

Verifiable is not the same as correct. The gold labels are still a human's opinion,
and the reward still encodes choices. Here:

```
invalid JSON or wrong schema  → 0
valid                         → 0.2 + 0.8 × F1 for that sentence
```

## 6. What reward hacking looks like

The policy raises its score without doing the task better. For this reward:

| exploit | what you would see | what blocks or detects it |
|---|---|---|
| answer with empty lists and bank the 0.2 | share of all-empty answers rises above the share of all-empty gold; recall falls | F1 term is worth 4× the format bonus |
| repeat a correct entity | repeated predictions | repeats count as false positives |
| list every capitalised phrase under every type | precision falls, entities per answer rises | false positives lower F1 |
| name only the safe, obvious entity | precision up, recall down | report both, not only F1 |
| invent entities | strings that are not in the input | mechanical check |
| exploit the parser (extra text, repeated keys) | high reward, odd raw output | whole-answer parse, strict schema |

Always read raw outputs and track precision, recall and length alongside reward. A
rising reward curve alone proves nothing: measure on data the reward never saw.

## 7. When you would not use RL

- You have the target outputs and SFT already reaches the quality you need.
- You cannot score an answer reliably. A bad reward is worse than no RL.
- The model almost never produces a good answer (no signal), or almost always does
  (no contrast within the group).
- The task's errors come from missing knowledge or noisy labels. Rewards cannot add
  facts, and pushing harder on noisy gold teaches the noise.
- The budget is small. Sampling 8 answers per prompt costs far more than one SFT
  pass; more or cleaner supervised data is often the cheaper gain. The SFT-extra
  control in this repo tests exactly that trade.

## 8. What this run showed

- SFT moved test micro F1 from 37.6 to 78.3. GRPO moved it to 79.1. The preregistered bar for
  GRPO was +2.0; it got +0.8, so it failed, although all three seeds improved.
- Training reward rose from about 0.79 to 0.83, KL stayed near 0.01 and answer length did not
  move: a small, contained change in behaviour.
- The share of prompts with no signal (all 8 samples scoring the same) rose from about 38% to
  80%. After SFT the model is already consistent, so GRPO has little to contrast. A likely
  reason for the small gain, not a tested one.
- The extra-data control gained +0.25, so data alone does not explain GRPO's edge.
- Interview one-liner: "RL gave a real but small gain that did not clear the bar I set, at about
  twice the training time of the SFT that did the heavy lifting."

## 9. Ten interview questions

**1. What is LoRA and why does it save memory?**
Freeze the weights, learn a low-rank correction `B·A` per layer. Gradients and
optimizer state exist only for `A` and `B`. Activation memory is unchanged.

**2. What do rank and alpha control?**
Rank limits how complex the correction can be. Alpha/rank scales its strength.
Higher rank means more capacity, more parameters, more risk of overfitting.

**3. Why do SFT before RL?**
RL learns from the model's own samples. It needs some good ones to reward, and SFT
gets the format and most of the behaviour in place cheaply.

**4. How does GRPO manage without a critic?**
It samples several answers per prompt and uses their mean reward as the baseline.
The advantage is each answer's distance from that mean, divided by the group's
standard deviation.

**5. What happens if every sample in a group gets the same reward?**
Zero advantage, so no policy-gradient signal from that prompt. Too many such prompts
means the task is too easy or too hard for the current model, or temperature is too
low.

**6. What does the KL penalty do, and what goes wrong without it?**
It anchors the policy to the starting model. Without it the policy can drift into
degenerate text that happens to score well.

**7. Why is a verifiable reward preferred over a reward model?**
It cannot be talked into a high score. A learned reward is itself an imperfect model
that the policy can exploit.

**8. How would you detect reward hacking?**
Compare reward with an independent held-out metric, watch precision, recall and
length, read high-reward outputs that are not exactly right, and check for strings
that are not in the input.

**9. Why hold out a test set if the reward is verifiable?**
The policy is trained on the reward for specific prompts, and settings are chosen on
validation data. Only untouched data shows generalisation.

**10. RL beat SFT by a point. Is that real?**
Check the spread across seeds, a paired interval over test examples, whether the SFT
baseline was tuned, and whether plain SFT on the same extra data does as well. Here the
gain was 0.8 (interval 0.5 to 1.1), the same on every seed in direction, and larger than
what the extra data bought; still below the 2-point bar.
