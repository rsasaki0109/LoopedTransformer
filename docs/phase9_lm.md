# Phase 9 — Looped causal language models (TinyStories, CPU)

The question: do the Phase 8 findings for images also hold for next-token prediction?
- accuracy per parameter and per FLOP;
- a loop count that can change at test time;
- deep supervision weighted towards later loops (the best ViT recipe).

All numbers below were measured on CPU. Each model was trained in one process with 1
thread, up to 4 processes in parallel, on a 4-core Intel Xeon @ 2.30 GHz (machine
`b1c37d2713`). 2 seeds per variant.

## Setup

**Data** (`scripts/prepare_tinystories.py`)
- TinyStories V2 (GPT-4 stories; Hugging Face dataset `roneneldan/TinyStories`,
  CDLA-Sharing-1.0).
  - Train: the first 300 MB of `TinyStoriesV2-GPT4-train.txt`, 384,130 stories,
    78.0M tokens.
  - Validation: all of `TinyStoriesV2-GPT4-valid.txt`, 27,629 stories, 5.58M tokens.
  - The text and token files are not committed. Their SHA-256 hashes are in every
    `result.json` under `data_meta`.
- Tokenizer: byte-level BPE with 4096 entries, trained on the first 50 MB of the train
  slice. It gives 3.97 characters per token. Stories are joined by `<|endoftext|>`.

**Model** (`scripts/train_lm.py`, the same cores as Phases 1–8)
- d=256, 4 heads, MLP 4×, RoPE, causal attention, tied input/output embeddings (4096 ×
  256 = 1.05M parameters), no dropout, context 256.
- Looped models: input injection `add`, no loop embedding.

| Variant | Blocks applied | Distinct blocks | Params |
|---|---:|---:|---:|
| `std_L6` | 6 | 6 | 5.79M |
| `std_L3` | 3 | 3 | 3.42M |
| `loop_T4` = prelude 1 + shared 1 × 4 + coda 1 | 6 | 3 | 3.42M |
| `loop_sup_lin` = `loop_T4` + a loss after every loop, loop t weighted by t | 6 | 3 | 3.42M |
| `loop_sup_rand`, `loop_sup_mid` = `loop_T4` + a loss after one earlier loop (§4) | 6 | 3 | 3.42M |
| `loop_moe_E4` = `loop_T4`, shared MLP → top-1 mixture of 4 expert MLPs (§5) | 6 | 3 (+3 MLPs) | 5.00M |
| `loop_perloop` = `loop_T4`, shared MLP → one MLP per loop index (§5) | 6 | 3 (+3 MLPs) | 5.00M |
| `loop_moe_E8`, `loop_moe_E16` = `loop_moe_E4` with 8 / 16 experts (§5b) | 6 | 3 (+7 / +15 MLPs) | 7.10M / 11.31M |
| `loop_moe_E8_supmid`, `loop_moe_E16_supmid` = `loop_moe_E8` / `E16` + the loss of `loop_sup_mid` (§5c) | 6 | 3 (+7 / +15 MLPs) | 7.10M / 11.31M |
| `std_L6_moe_E2`, `std_L6_moe_E3` = `std_L6` with a top-1 mixture of 2 / 3 expert MLPs in every block (§5d) | 6 | 6 (+6 / +12 MLPs) | 8.94M / 12.10M |

So the looped models match the FLOPs of `std_L6` and the parameters of `std_L3`.

**Training**
- AdamW (lr 1e-3, β = 0.9 / 0.95, weight decay 0.1 on matrices only), OneCycle with 5 %
  warm-up and cosine decay to lr/250, gradient clipping at 1.0.
- Batch 32 × 256 tokens, 5000 steps = 41.0M tokens. That is about half of the train
  slice, so no token was seen twice.
- Runs resumed from step checkpoints 3–11 times across container restarts and 1-hour
  run windows.

**Evaluation**
- Mean next-token loss on 512 fixed, evenly spaced windows of 256 tokens of the
  validation file (131k tokens), the same for every model and seed.
- From the last step, with no checkpoint selection.
- Perplexity = exp(loss).

Results: `results/phase9_lm/b1c37d2713/<variant>__s<seed>/result.json` (with greedy
samples from 3 fixed prompts).

## Results

### 1. Same parameters, same FLOPs

Validation loss after 5000 steps (lower is better):

| Variant | Params | seed 0 | seed 1 | **mean** | ppl (of mean) | Train time | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `std_L3` | 3.42M | 1.7969 | 1.7749 | **1.7859** | 5.97 | 2.9–3.1 h | 1.6 GB |
| `std_L6` | 5.79M | 1.6906 | 1.6867 | **1.6886** | 5.41 | 4.6–5.2 h | 2.2–2.3 GB |
| `loop_T4` | 3.42M | 1.7561 | 1.7541 | **1.7551** | 5.78 | 4.6–4.8 h | 2.1–2.2 GB |
| `loop_sup_lin` (T=4) | 3.42M | 1.7772 | 1.7589 | **1.7681** | 5.86 | 9.6–9.7 h | 3.8–3.9 GB |

Train times were measured with 1–4 processes sharing the 4 cores, so they are only
rough.

Paired differences per seed:

| Comparison | seed 0 | seed 1 |
|---|---:|---:|
| `loop_T4` − `std_L3` (same params) | −0.041 | −0.021 |
| `loop_T4` − `std_L6` (same FLOPs) | +0.066 | +0.067 |
| `std_L6` − `std_L3` (2× params and FLOPs) | −0.106 | −0.088 |
| `loop_sup_lin` − `loop_T4` | +0.021 | +0.005 |

- **Per parameter, looping helps, but much less than for images.**
  - `loop_T4` beats `std_L3` on both seeds, by 0.031 on average.
  - That is about a third of what doubling the distinct blocks gives (`std_L6`: −0.097).
- **Per FLOP, the looped model clearly loses.** It is 0.066–0.067 behind `std_L6` on
  both seeds. On CIFAR-10 at 60 epochs the same comparison was a tie (Phase 8 §8b). For
  next-token prediction, distinct weights matter more than repeated depth in this
  setting.

### 2. Test-time loop count

Validation loss by loop count, mean of 2 seeds:

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` | 3.110 | 2.001 | 1.792 | **1.755** | 1.774 | 1.816 | 1.917 |
| `loop_sup_lin` | 1.837 | 1.770 | **1.762** | 1.768 | 1.782 | 1.800 | 1.842 |

For reference, at the same number of blocks applied (T + 2):
- `std_L3` (3 blocks) is at 1.786;
- `std_L6` (6 blocks) is at 1.689.

- **Fixed-T training: usable only near T=4**, as for images.
  - At T=1 the loss is 3.11 (the seeds give 3.19 and 3.03), and the greedy samples
    break down into repetition. For example, "They were deep. They deep."
  - More loops than trained make it worse (1.917 at T=8).
- **Deep supervision trades the best loss for a model that works at every T.**
  - At T=4 it is 0.013 worse than `loop_T4` on average (+0.021 / +0.005 per seed). With
    images it was 0.67 points better.
  - Its best loop count is T=3 (1.762), still 0.007 above `loop_T4` at T=4.
  - At T=2 (4 blocks applied) it reaches 1.770, below `std_L3` at 3 blocks (1.786).
  - At T=1 (3 blocks) it reaches 1.837, 0.05 above `std_L3`. The samples at T=1 are
    fluent, against the broken T=1 samples of `loop_T4`.
- **Deep supervision is expensive for a language model.**
  - Training took about 2.0× as long as `loop_T4` (9.6 h vs 4.7 h) and 1.8× the peak
    memory.
  - The reason is the output projection to 4096 tokens, which runs after every loop.
    Per token it costs slightly more than a block (256 × 4096 = 1.05M vs about
    12 × 256² = 0.79M multiply-adds). For the 10-class ViT head this cost was small (about +35 to +66 %).

### 3. Per-token adaptive loops at generation time (KV cache)

Script: `scripts/lm_adaptive_eval.py`. Results: `results/phase9_lm_adaptive/b1c37d2713/`.

**Setup.**
- Each validation window is fed one token at a time through the KV cache, as in
  generation (Phase 7 `adaptive_step`).
- Each token stops after the first loop whose halting statistic passes the threshold,
  at most 4 loops. Later tokens read the K/V of skipped loops from the token's last
  executed loop (KV filling).
- Halting rules:
  - `confidence` τ: max next-token probability ≥ τ.
  - `output` ε: KL between consecutive loops' next-token distributions < ε. Needs at
    least 2 loops.
  - `hidden` ε: relative change of the loop state < ε. Needs no decoding inside the loop.
- Data: 64 fixed windows × 256 tokens (16,384 tokens) from the validation file.
- Losses are the mean of seeds 0 and 1. Streaming at fixed T reproduces the full-forward
  loss (checked in a test).

**Quality: loss vs mean loops per token** (mean of 2 seeds)

| Model | Rule | Mean loops | Loss |
|---|---|---|---|
| `std_L3` | — (3 blocks) | — | 1.791 |
| `std_L6` | — (6 blocks) | — | 1.692 |
| `loop_sup_lin` | fixed T=1 / 2 / 3 / 4 | 1 / 2 / 3 / 4 | 1.844 / 1.772 / 1.763 / 1.770 |
| `loop_sup_lin` | confidence 0.5 / 0.7 / 0.9 | 2.31 / 2.93 / 3.49 | 1.843 / 1.813 / 1.783 |
| `loop_sup_lin` | output (KL) 1.0 / 0.1 / 0.01 | 2.00 / 2.27 / 3.44 | 1.772 / 1.772 / 1.772 |
| `loop_sup_lin` | hidden 0.5 / 0.45 / 0.4 / 0.33 | 2.14 / 2.88 / 3.00 / 3.40 | 1.772 / 1.766 / 1.763 / 1.767 |
| `loop_T4` | fixed T=2 / 3 / 4 | 2 / 3 / 4 | 2.004 / 1.794 / 1.756 |
| `loop_T4` | confidence 0.7 / 0.9 | 3.18 / 3.64 | 1.873 / 1.779 |
| `loop_T4` | output (KL) 0.3 / 0.1 / 0.03 | 2.71 / 3.27 / 3.74 | 1.844 / 1.779 / 1.760 |
| `loop_T4` | hidden 0.45 / 0.33 | 2.99 / 3.64 | 1.797 / 1.771 |

**Generation speed** (seed 0, batch 1, 1 thread, greedy, 3 prompts × 5 rounds in
shuffled paired order, 62 timed tokens per prompt, prefill excluded)

| Model / rule | Mean loops | ms per token |
|---|---|---|
| `std_L3` | — | 1.48 |
| `std_L6` | — | 2.54 |
| `loop_sup_lin` fixed T=1 / 2 / 3 / 4 | 1 / 2 / 3 / 4 | 1.60 / 2.03 / 2.36 / 2.92 |
| `loop_sup_lin` output (KL) 0.1 | 2.15 | 3.21 |
| `loop_sup_lin` hidden 0.45 | 2.92 | 2.61 |
| `loop_sup_lin` confidence 0.9 | 3.24 | 4.88 |

**Observations.**
- **No rule beats the fixed-T curve of the deep-supervised model.**
  - `confidence` is worse than fixed T at the same mean loops. For example, 1.783 at
    3.49 loops, against 1.772 at fixed T=2.
  - `output` (KL) stays at 1.772 from 2.0 to 3.4 mean loops, the same as fixed T=2.
    The extra loops it spends buy nothing.
  - `hidden` follows the fixed curve. At ε=0.4 every token stops at exactly 3 loops,
    because the state change hardly varies across tokens (median 0.475 / 0.326 / 0.246
    after loops 2 / 3 / 4, 10–90 % range about ±0.02).
  - The cause is that fixed T=2 is already within 0.009 of the best fixed T (T=3). There
    is little left to save.
- **For `loop_T4` (no deep supervision), KL halting is slightly above the fixed curve.**
  - 1.779 at 3.27 loops and 1.760 at 3.74 loops.
  - Linear interpolation between fixed T=3 and T=4 gives 1.784 and 1.766 at those loop
    counts. The gain is 0.004–0.006, the same sign in both seeds.
- **At batch 1 on CPU, adaptive halting is slower than fixed T.**
  - KL with 2.15 mean loops (3.21 ms) is slower than fixed T=4 (2.92 ms). Confidence
    with 3.24 loops (4.88 ms) is 1.7× fixed T=4.
  - Both rules run the coda and the 4096-way output projection after every loop. The
    hidden rule avoids this, but at 2.92 loops it is still slower than fixed T=3
    (2.61 vs 2.36 ms).
  - The fastest way to use fewer loops is to choose a smaller fixed T. `loop_sup_lin` at
    T=2 gives 1.772 at 2.03 ms. `std_L3` gives 1.791 at 1.48 ms, and `std_L6` gives
    1.692 at 2.54 ms.

### 4. Cheaper deep supervision: one extra loss instead of three

Deep supervision after every loop doubled training time (§2). Most of the extra cost is
the coda block and the 4096-way output projection, which run after every loop. Two
variants decode only one earlier loop per step:

- `loop_sup_rand`: the final loop plus one loop t < 4, drawn with p(t) ∝ t. The weights
  are 0.4 (final) and 0.6 (loop t). On average this gives the same loss as `loop_sup_lin`
  (unit-tested).
- `loop_sup_mid`: the final loop plus the fixed loop 2, weights 0.5 / 0.5.

Setup:
- Same data, schedule and batches as §1. The loop draw uses its own random generator.
- 2 seeds, 4 runs in parallel on the 4-core machine, as in the first sweep.

**Validation loss by test-time loop count** (mean of 2 seeds; per-seed values are in
`result.json`)

| Variant | T=1 | T=2 | T=3 | T=4 | T=6 | T=8 | Train time | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| `loop_T4` (no deep supervision) | 3.110 | 2.001 | 1.792 | **1.755** | 1.816 | 1.917 | 4.6–4.8 h | 2.1–2.2 GB |
| `loop_sup_lin` (every loop) | **1.837** | 1.770 | 1.762 | 1.768 | 1.800 | 1.842 | 9.6–9.7 h | 3.8–3.9 GB |
| `loop_sup_rand` (one drawn loop) | 1.852 | 1.778 | 1.770 | 1.777 | 1.807 | 1.843 | 5.9–6.0 h | 2.9 GB |
| `loop_sup_mid` (loop 2) | 2.012 | **1.768** | **1.760** | 1.767 | 1.803 | 1.850 | 6.0 h | 2.9 GB |

At T=4, per seed:
- `loop_sup_mid`: 1.7745 / 1.7602.
- `loop_sup_rand`: 1.7822 / 1.7713.
- `loop_sup_lin`: 1.7772 / 1.7589.

**Observations**
- **`loop_sup_mid` matches full deep supervision from T=2 upwards at 62 % of its training
  time.**
  - It is within ±0.003 of `loop_sup_lin` for T = 2 to 6 (mean of seeds), and 0.008
    worse at T=8.
  - At T=4: −0.003 in seed 0 and +0.001 in seed 1.
  - Training took 6.0 h vs 9.6 h, and peak memory 2.9 GB vs 3.85 GB. That is still
    +26 % time over `loop_T4`.
- **Only the supervised loop counts become usable.**
  - `loop_sup_mid` at T=1 (never supervised) is 2.012. That is 0.18 worse than
    `loop_sup_lin`, though still far better than `loop_T4` (3.110).
  - Its greedy samples at T=1 are still fluent ("Once upon a time, there was a little
    girl named Lily. She loved to play outside. ...").
- **Drawing the loop at random costs accuracy at every T.**
  - `loop_sup_rand` is 0.007–0.009 worse than `loop_sup_lin` from T=2 to T=6, and 0.015 worse at T=1 (both
    seeds worse at T=4: +0.005 / +0.012), at the same cost as `loop_sup_mid`.
  - It keeps T=1 usable (1.852), unlike `loop_sup_mid`.
- **None of the variants closes the gap to `loop_T4` at T=4.** Every deep-supervised
  variant stays +0.01 to +0.02 behind it.

**Gap to `std_L6` during training** (from the logged validation curves of §1, 64
windows; not a longer-training experiment):
- `loop_T4` − `std_L6` is −0.009 / −0.020 at step 500 and +0.032 / +0.020 at step 1000.
- From step 2000 to 5000 it stays at +0.051 to +0.068, ending at +0.061 / +0.067.
- Within this schedule the gap does not shrink as training goes on.

### 5. Looped mixture of experts: more MLP parameters at the same FLOPs

Idea from [alfredplpl/Vision-Looped-MoE-Transfomer](https://github.com/alfredplpl/Vision-Looped-MoE-Transfomer)
(MIT): give the looped block a top-1 sparse mixture-of-experts MLP. It adds parameters
without adding FLOPs per token. That targets the gap of §1: at the same FLOPs, `loop_T4`
has 2.4M fewer parameters than `std_L6`. The implementation here is our own.

**Variants**
- `loop_moe_E4`
  - The shared block's MLP becomes 4 expert MLPs (each 256→1024→256, like the dense one),
    plus a bias-free router.
  - Each token runs one expert per loop, scaled by its router probability. It can pick a
    different expert at each loop.
  - The Switch load-balancing loss is added with weight 0.01.
  - Prelude, coda and attention stay dense and shared.
- `loop_perloop` (the control): the same 4 MLPs, but loop t always uses MLP t. Routing is
  by loop index instead of by token.

Both have 5.00M parameters: 86 % of `std_L6`, with the FLOPs of `std_L6` and `loop_T4`
(plus the router: 256×4 multiply-adds per token per loop). Same data, schedule and
batches as §1, 2 seeds, 4 runs in parallel.

**Validation loss** (512 windows, after 5000 steps)

| Variant | Params | seed 0 | seed 1 | mean | − `std_L6` | − `loop_T4` | Train time | Peak RSS |
|---|---:|---|---|---|---|---|---|---|
| `std_L6` | 5.79M | 1.6906 | 1.6867 | 1.6886 | — | −0.067 | 4.6–5.2 h | 2.2–2.3 GB |
| `loop_T4` | 3.42M | 1.7561 | 1.7541 | 1.7551 | +0.066 / +0.067 | — | 4.6–4.8 h | 2.1–2.2 GB |
| `loop_perloop` | 5.00M | 1.7089 | 1.7087 | 1.7088 | +0.018 / +0.022 | −0.047 / −0.045 | 4.6–4.7 h | 2.3 GB |
| `loop_moe_E4` | 5.00M | 1.7078 | 1.7125 | 1.7102 | +0.017 / +0.026 | −0.048 / −0.042 | 4.8 h | 2.4 GB |

**Loss by test-time loop count** (mean of 2 seeds; trained at T=4)

| Variant | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=8 |
|---|---|---|---|---|---|---|---|
| `loop_T4` | 3.110 | 2.001 | 1.792 | 1.755 | 1.774 | 1.816 | 1.917 |
| `loop_perloop` | 3.943 | 2.311 | 1.845 | **1.709** | 1.744 | 1.814 | 1.975 |
| `loop_moe_E4` | **2.935** | **1.932** | **1.745** | 1.710 | **1.725** | **1.760** | **1.845** |

For `loop_perloop`, loop counts above 4 reuse MLP 4.

**Routing of `loop_moe_E4`** (64 validation windows, 16,384 tokens per loop)
- Expert loads are balanced: every expert gets 22–28 % of the tokens at every loop, in
  both seeds.
- 82–89 % of tokens keep the expert they used in the previous loop:
  - seed 0: 0.823 / 0.827 / 0.867 for loops 2 / 3 / 4;
  - seed 1: 0.822 / 0.864 / 0.890.
- So the experts split mainly by token, not by loop.

**Observations**
- **Extra MLP parameters close most of the per-FLOP gap.**
  - At the same FLOPs as `std_L6`, both variants cut the gap from +0.066 to about +0.02,
    with 86 % of its parameters.
  - Training time is that of `loop_T4` (+0 to +4 %, on the same 4-core machine).
- **At the trained loop count, token routing is no better than loop-index routing.** At
  T=4 the two differ by −0.001 / +0.004 per seed.
- **Token routing keeps other loop counts usable; loop-index routing does not.**
  - `loop_moe_E4` beats `loop_T4` at every loop count, e.g. T=2 1.932 vs 2.001, T=8
    1.845 vs 1.917.
  - `loop_perloop` is worse than `loop_T4` at T=1–3 and T=8, and about equal at T=6 (1.814 vs 1.816). Its MLPs are
    tied to a loop position.
- **What this does not show:**
  - whether more experts (the reference model uses 64) help further;
  - whether MoE and deep supervision combine;
  - how the per-token expert loop runs on CPU at inference.
  - The router overhead is small, but the per-expert gather/scatter added about 3 % to
    training time here.

### 5b. More experts at the same FLOPs

Same as `loop_moe_E4`, with 8 and 16 experts. The FLOPs per token stay those of `std_L6`
(one expert per token per loop, plus a router of 256×E multiply-adds). 2 seeds each.

**Validation loss** (512 windows, after 5000 steps)

| Variant | Params | seed 0 | seed 1 | mean | − `std_L6` (per seed) | Train time | Peak RSS |
|---|---:|---|---|---|---|---|---|
| `std_L6` | 5.79M | 1.6906 | 1.6867 | 1.6886 | — | 4.6–5.2 h | 2.2–2.3 GB |
| `loop_T4` | 3.42M | 1.7561 | 1.7541 | 1.7551 | +0.066 / +0.067 | 4.6–4.8 h | 2.1–2.2 GB |
| `loop_moe_E4` | 5.00M | 1.7078 | 1.7125 | 1.7102 | +0.017 / +0.026 | 4.8 h | 2.4 GB |
| `loop_moe_E8` | 7.10M | 1.6846 | 1.6803 | 1.6824 | **−0.006 / −0.006** | 4.8 h | 2.2 GB |
| `loop_moe_E16` | 11.31M | 1.6614 | 1.6687 | 1.6651 | **−0.029 / −0.018** | 5.0 h | 2.3–2.4 GB |

**Loss by test-time loop count** (mean of 2 seeds; trained at T=4)

| Variant | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=8 |
|---|---|---|---|---|---|---|---|
| `loop_moe_E4` | 2.935 | 1.932 | 1.745 | 1.710 | 1.725 | 1.760 | 1.845 |
| `loop_moe_E8` | 2.884 | 1.901 | 1.716 | 1.682 | 1.697 | 1.729 | 1.808 |
| `loop_moe_E16` | 2.857 | 1.879 | 1.698 | 1.665 | 1.678 | 1.709 | 1.786 |

**Routing** (64 validation windows; per seed)
- Expert loads stay spread out:
  - E8: 9–16 % of tokens per expert at every loop (uniform: 12.5 %);
  - E16: 3.4–9.9 % (uniform: 6.25 %).
- Fraction of tokens that keep the previous loop's expert, for loops 2 / 3 / 4:
  - E8: 0.855 / 0.872 / 0.898 and 0.819 / 0.839 / 0.877;
  - E16: 0.736 / 0.772 / 0.834 and 0.705 / 0.770 / 0.820.
  - With more experts, more tokens switch expert between loops, but most still keep it.

**Observations**
- **With 8 experts, the looped model matches and passes `std_L6` at the same FLOPs.**
  - E8 is −0.006 in both seeds. E16 is −0.029 / −0.018.
  - Training time is that of `std_L6` and `loop_T4` (4.8–5.0 h on the same machine),
    and peak memory is similar (2.2–2.4 GB).
  - The per-FLOP gap of §1 (+0.066) is gone.
- **The loss falls steadily with the number of experts:** 1.755 (dense) → 1.710 (E4) →
  1.682 (E8) → 1.665 (E16).
  - Each doubling gains less: −0.028, then −0.017.
  - The gain holds at every test-time loop count from 1 to 8.
- **This is a FLOP comparison, not a parameter comparison.**
  - E8 has 1.23× and E16 1.95× the parameters of `std_L6`. E4, with 86 % of them, is
    still behind.
  - The point is that a sparse MoE lets a looped model buy back the parameters looping
    removes, without extra compute per token.
  - Memory for the weights is larger, so on CPU it costs RAM and memory bandwidth at
    inference. That was not measured here.

### 5c. Looped MoE with cheap deep supervision

§4 made every loop count from 2 upwards usable for a dense looped model at 62 % of the
cost of full deep supervision. §5b made the looped model beat `std_L6` with 8 or 16
experts. This section combines the two: `loop_moe_E8_supmid` and `loop_moe_E16_supmid`
train the MoE models of §5b with the `loop_sup_mid` loss (final loop + loop 2, weights
0.5 / 0.5).

Setup:
- Same data, schedule, batches and balance loss (0.01) as §5b.
- 2 seeds, 4 runs in parallel, resumed 7 times across 1-hour windows.

**Validation loss by test-time loop count** (mean of 2 seeds; trained at T=4)

| Variant | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=8 | Train time | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| `std_L6` (reference) | — | — | — | 1.689 | — | — | — | 4.6–5.2 h | 2.1–2.2 GB |
| `loop_sup_mid` (dense, §4) | 2.012 | 1.768 | 1.760 | 1.767 | 1.783 | 1.803 | 1.850 | 6.0 h | 2.8–2.9 GB |
| `loop_moe_E8` (§5b) | 2.884 | 1.901 | 1.716 | **1.682** | 1.697 | 1.729 | 1.808 | 4.8 h | 2.2 GB |
| `loop_moe_E8_supmid` | **1.877** | **1.696** | **1.684** | 1.689 | 1.702 | 1.718 | 1.758 | 6.4–6.5 h | 2.8 GB |
| `loop_moe_E16` (§5b) | 2.857 | 1.879 | 1.698 | **1.665** | 1.678 | 1.709 | 1.786 | 5.0 h | 2.3 GB |
| `loop_moe_E16_supmid` | **1.865** | **1.682** | **1.669** | 1.674 | 1.685 | 1.701 | 1.736 | 6.6 h | 2.9–3.1 GB |

Per seed:
- `loop_moe_E8_supmid` at T=4: 1.6884 / 1.6899. That is +0.004 / +0.010 vs `loop_moe_E8`
  and −0.002 / +0.003 vs `std_L6` (1.6906 / 1.6867).
- `loop_moe_E16_supmid` at T=4: 1.6724 / 1.6755. That is +0.011 / +0.007 vs `loop_moe_E16`
  and −0.018 / −0.011 vs `std_L6`.
- `loop_moe_E16_supmid` at T=2: 1.681 / 1.684, at T=3: 1.668 / 1.671. Both seeds beat
  `std_L6` at both loop counts.

**Routing** (64 validation windows): the fraction of tokens that keep the previous loop's
expert, for loops 2 / 3 / 4, is 0.858 / 0.872 / 0.885 and 0.847 / 0.858 / 0.878 for E8,
and 0.736 / 0.767 / 0.822 and 0.700 / 0.733 / 0.792 for E16. That is within the range
of §5b.

**CPU decoding speed** (`scripts/lm_adaptive_eval.py timing`, same setup as §6: seed-0
models, batch 1, KV cache, 1 thread, 3 prompts × 10 rounds. Results:
`results/phase9_lm_moe_supmid/b1c37d2713/timing.json`)

| Model | T=1 | T=2 | T=3 | T=4 |
|---|---|---|---|---|
| `std_L6` (6 blocks) | — | — | — | 2.68 |
| `loop_moe_E8` | 1.85 | 2.48 | 3.01 | 3.53 |
| `loop_moe_E8_supmid` | 1.89 | 2.42 | 3.11 | 3.48 |
| `loop_moe_E16` | 1.98 | 2.51 | 3.10 | 3.61 |
| `loop_moe_E16_supmid` | 1.96 | 2.52 | 3.04 | 3.55 |

ms per generated token, mean (medians in the JSON).
- This is a separate session from §6. Every model is 7–13 % slower than in §6 (for
  example `std_L6` 2.68 vs 2.50 ms), so only compare within this table.
- Models with the same architecture (with and without deep supervision) differ by up
  to 3 % at the same T. That is a rough size for the timing noise.

**Observations**
- **Deep supervision costs the MoE models about as much at T=4 as it costs the dense
  model.** +0.007 (E8) and +0.009 (E16) on average vs +0.012 for `loop_sup_mid` vs
  `loop_T4`. E8 falls back to a tie with `std_L6`; E16 stays ahead (−0.015 on average).
- **In exchange, the best loop count moves down to T=3, and T=2 becomes nearly as good.**
  - E16 with deep supervision is 1.669 at T=3 and 1.682 at T=2. Without it, these were
    1.698 and 1.879.
  - E8: 1.684 at T=3 and 1.696 at T=2, vs 1.716 and 1.901.
  - T=3 is within 0.002 (E8) and 0.004 (E16) of the same model without deep
    supervision at T=4.
- **T=1 stays usable, unlike dense `loop_sup_mid`.** 1.877 / 1.865 vs 2.012 for
  `loop_sup_mid`, although loop 1 was never supervised in any of them. The cause was not
  measured.
- **The models degrade much less above T=4:** at T=8, 1.758 / 1.736 vs 1.808 / 1.786
  without deep supervision.
- **E16 with deep supervision at T=2 is the first looped model here that beats `std_L6`
  in loss and is not slower on CPU.**
  - Loss: 1.682 vs 1.689 (−0.006; per seed −0.010 / −0.003).
  - Speed: 2.52 vs 2.68 ms per token (−6 %; medians 2.46 vs 2.58 ms, −5 %).
  - Both margins are small. The speed margin is about twice the timing noise above,
    measured in one session.
  - It has 1.95× the parameters of `std_L6` (43 MB vs 22 MB of fp32 weights).
- **Training costs +32 to +35 % time and about +0.6 GB peak memory** over the MoE models
  without deep supervision (6.4–6.6 h vs 4.8–5.0 h).

### 5d. Control: the same MoE in a standard model

§5b compared the looped MoE with a dense `std_L6`. A standard model can also take a MoE,
so §5b alone does not say whether looping helps or whether the MoE does all the work.
The control gives every block of `std_L6` a top-1 mixture of experts, with the same
router, gate and balance loss (0.01):

- `std_L6_moe_E2`: 2 experts per block, 8.94M parameters, vs `loop_moe_E8` (7.10M);
- `std_L6_moe_E3`: 3 experts per block, 12.10M parameters, vs `loop_moe_E16` (11.31M).

Each control has the FLOPs of `std_L6` and at least the parameters of the looped model
it is compared with (+26 % and +7 %).

Setup:
- Same data, schedule and batches as §1. 2 seeds, 4 runs in parallel.
- Resumed 5 times, including once after a container restart.
- During the first hour, the browser demo was exported and tested on the same machine.
  So the training times are slightly high.

**Validation loss** (512 windows)

| Variant | Params | Seed 0 | Seed 1 | Mean | Train time | Peak RSS |
|---|---:|---|---|---|---|---|
| `std_L6` (dense) | 5.79M | 1.6906 | 1.6867 | 1.6886 | 4.6–5.2 h | 2.1–2.2 GB |
| `std_L6_moe_E2` | 8.94M | 1.6826 | 1.6628 | 1.6727 | 5.4 h | 2.4 GB |
| `loop_moe_E8` (§5b) | 7.10M | 1.6846 | 1.6803 | 1.6824 | 4.8 h | 2.2 GB |
| `std_L6_moe_E3` | 12.10M | 1.6682 | 1.6803 | 1.6743 | 5.4 h | 2.5 GB |
| `loop_moe_E16` (§5b) | 11.31M | 1.6614 | 1.6687 | **1.6651** | 5.0 h | 2.3 GB |
| `loop_moe_E16_supmid` (§5c) at T=3 | 11.31M | 1.668 | 1.671 | 1.669 | 6.6 h | 2.9–3.1 GB |

**Routing**
- The standard models spread tokens less evenly than the looped ones.
- Per block and seed, the most-used expert takes 71–82 % of tokens in E2 (uniform:
  50 %) and 53–63 % in E3 (uniform: 33 %).
- One block of `std_L6_moe_E3` seed 1 sends only 5.7 % of tokens to one of its experts.

**CPU decoding speed** (`scripts/lm_adaptive_eval.py timing`, same setup as §6: seed-0
models, batch 1, KV cache, 1 thread, 3 prompts × 10 rounds. Results:
`results/phase9_lm_stdmoe/b1c37d2713/timing.json`)

| Model | T=1 | T=2 | T=3 | T=4 |
|---|---|---|---|---|
| `std_L6` (6 blocks) | — | — | — | 2.46 |
| `std_L6_moe_E2` (6 blocks) | — | — | — | 3.14 |
| `std_L6_moe_E3` (6 blocks) | — | — | — | 3.25 |
| `loop_moe_E8` | 1.79 | 2.33 | 2.87 | 3.38 |
| `loop_moe_E16` | 1.77 | 2.41 | 2.92 | 3.55 |
| `loop_moe_E16_supmid` | 1.81 | 2.47 | 2.95 | 3.49 |

ms per generated token, mean (medians in the JSON). A first run of this session with
5 of the 6 models gave times within 5 % of these. That run was overwritten by this one.

**Observations**
- **The MoE alone explains only part of the looped model's gain.**
  - In the standard model, experts help a little: −0.016 (E2) and −0.014 (E3) vs dense
    `std_L6`. E3 is no better than E2.
  - In the looped model they help much more: −0.073 (E8) and −0.090 (E16) vs dense
    `loop_T4` (1.755).
- **At about 7–9M parameters the standard MoE is better.**
  - `std_L6_moe_E2` beats `loop_moe_E8` in both seeds (−0.002 / −0.018), with 26 % more
    parameters.
- **At about 11–12M parameters the looped MoE is better, in all 4 seeds** (see the
  4-seed table below).
  - `loop_moe_E16` beats `std_L6_moe_E3` by 0.018 on average, with 7 % fewer parameters.
    It is the best model of this phase.
  - With 2 seeds the margins (−0.007 / −0.012) were about the size of the seed spread,
    so two more seeds were trained for this pair.
- **The standard MoE is slower per token than its parameter count suggests.**
  - It has a router and an expert dispatch in all 6 blocks, so at batch 1 it is 28–32 %
    slower than `std_L6`.
  - The looped MoE at T=4 is a further 4–9 % slower than the standard MoE.
- **Per millisecond, the looped models with fewer loops do best here.**
  - `loop_moe_E16_supmid` at T=3: 1.669 at 2.95 ms (2 seeds). `std_L6_moe_E3`: 1.681 at
    3.25 ms (4 seeds; 1.674 for seeds 0–1). So it matches or beats the standard MoE at
    9 % less time per token. Per seed for seeds 0–1: 1.668 vs 1.668, and 1.671 vs 1.680.
  - At T=2 (2.47 ms, the time of dense `std_L6`) it is 1.682: about the 4-seed mean of
    `std_L6_moe_E3`, and 0.006 ahead of dense `std_L6`.

**Two more seeds for the ~12M pair** (seeds 2 and 3; same setup, resumed 6 times)

| Seed | `loop_moe_E16` (11.31M) | `std_L6_moe_E3` (12.10M) | Difference |
|---|---|---|---|
| 0 | 1.6614 | 1.6682 | −0.0068 |
| 1 | 1.6687 | 1.6803 | −0.0116 |
| 2 | 1.6622 | 1.6969 | −0.0347 |
| 3 | 1.6597 | 1.6791 | −0.0194 |
| Mean (SD) | **1.6630** (0.0039) | 1.6811 (0.0118) | **−0.0181** (0.0122) |

- The looped MoE is better in 4 of 4 seeds. A paired t-test over the 4 seeds gives
  t(3) = −2.97, two-sided p = 0.059. That is not below 0.05, so a few more seeds would
  be needed for a firm claim.
- The looped MoE varies less across seeds (SD 0.004 vs 0.012).
- Its loss by test-time loop count for seeds 2–3 matches seeds 0–1. The 4-seed means at
  T = 1 / 2 / 3 / 4 / 8 are 2.896 / 1.878 / 1.696 / 1.663 / 1.776.
- Routing of the standard MoE in seeds 2–3:
  - the most-used expert takes 34–68 % of a block's tokens (uniform: 33 %);
  - one block of seed 3 sends only 4.6 % of tokens to one of its experts.
- Training time for seeds 2–3: 5.8 h (looped) and 5.5 h (standard). Seeds 0–1 took
  5.0 h and 5.4 h. The run windows were shared between the 4 runs and the load varied,
  so these times are only rough.

### 6. CPU decoding speed of the looped MoE models

Script: `scripts/lm_adaptive_eval.py timing`. Results:
`results/phase9_lm_moe/b1c37d2713/timing.json`.

**Setup**
- Seed-0 models, greedy generation at batch 1 with the KV cache, 1 thread.
- 3 prompts × 10 rounds in shuffled paired order, 62 timed tokens per prompt (prefill
  excluded).
- Measured on an otherwise idle machine. A first run, made before a container restart
  and before the single-token MoE fast path below, gave noisier times (e.g. `loop_T4`
  slower at T=2 than at T=3), so it was repeated. Only the repeat is reported.
- For one token, the MoE calls the chosen expert directly instead of sorting and
  splitting tokens by expert. The output is identical; the streaming tests cover it.

**ms per generated token** (mean; median in the JSON) and fp32 weight size

| Model | Weights | T=1 | T=2 | T=3 | T=4 | Loss at T=4 (mean of 2 seeds) |
|---|---:|---|---|---|---|---|
| `std_L3` | 13.0 MB | — | — | 1.48 | — | 1.786 (3 blocks) |
| `std_L6` | 22.1 MB | — | — | — | 2.50 (6 blocks) | 1.689 |
| `loop_T4` | 13.0 MB | 1.47 | 1.97 | 2.51 | 2.85 | 1.755 |
| `loop_moe_E4` | 19.1 MB | 1.64 | 2.14 | 2.70 | 3.12 | 1.710 |
| `loop_moe_E8` | 27.1 MB | 1.75 | 2.11 | 2.60 | 3.15 | 1.682 |
| `loop_moe_E16` | 43.1 MB | 1.60 | 2.25 | 2.65 | 3.28 | 1.665 |

The `std_*` rows are placed under their block count.

**Observations**
- **Looping costs about 14 % per token at batch 1, at the same FLOPs.** `loop_T4` at T=4
  takes 2.85 ms vs 2.50 ms for `std_L6`. The looped step path has extra per-loop work
  (input injection, per-loop cache slots).
- **The MoE adds 9–15 % more** (3.12–3.28 ms at T=4), almost independent of the number
  of experts. One expert runs per token, and the router is tiny. The weights grow from
  13 MB to 43 MB without a measurable effect on speed at this size. The cause was not
  measured.
- **Per millisecond, the MoE models do not beat `std_L6` on this machine.**
  - E16 at T=4 is 0.024 better in loss, but 31 % slower per token (3.28 vs 2.50 ms).
  - E16 at T=3 (2.65 ms, 6 % slower) is 0.009 worse (1.698 vs 1.689).
  - The FLOP match of §5b does not turn into a wall-clock match, because of the looped
    and MoE overheads at batch 1.

## What this says

- **Looping a block is a weak substitute for distinct blocks in language modelling.**
  At the same parameters it helps (−0.031 loss), but the same FLOPs spent on distinct
  blocks help three times more. The per-FLOP tie seen for images does not carry over.
  - Most of that gap is MLP parameters. Giving the shared block 4 MLPs (as a top-1 MoE or
    one per loop) at the same FLOPs cuts it from +0.066 to about +0.02 (§5).
  - The MoE version also keeps working at other loop counts.
  - With 8 or 16 experts the looped model beats `std_L6` at the same FLOPs (−0.006 and
    −0.024 on average, §5b). It does so with more parameters.
  - A standard model with the same MoE in every block (§5d) gains much less from it
    (−0.014 to −0.016). Matched by parameters, it is 0.010 better than the 8-expert looped
    model (2 seeds), but worse than the 16-expert one in all 4 seeds (by 0.018 on average;
    paired t-test p = 0.059).
  - Adding the cheap deep-supervision loss to the 16-expert model costs 0.009 at T=4, but
    lets it run at T=2 with a loss (1.682) still below `std_L6`. At batch 1 on CPU that
    is about 5 % faster than `std_L6` (§5c), the only wall-clock win in this phase.
- **The anytime property carries over, the accuracy gain of deep supervision does not.**
  - Deep supervision makes every loop count from 1 to 8 usable (1.84 → 1.76 → 1.84).
  - It no longer improves the best loss, and it doubles training time because the
    vocabulary projection runs after every loop.
  - Supervising only the final loop and loop 2 keeps T=2 to 6 as good at 62 % of the
    time (§4). Only T=1 is lost.
- **Per-token adaptive depth does not pay off here.** The deep-supervised model already
  runs well at a small fixed T. Halting rules that decode inside the loop cost more time
  than the loops they skip (§3).
- **Limits:**
  - 2 seeds, one width (d=256), one data budget (41M tokens, under one epoch), context
    256, one tokenizer;
  - the adaptive-depth study (§3) covers one width, 4 trained loops and batch-1 CPU decoding only.

## Not done yet

- Longer training and larger models. The ViT per-FLOP gap closed or opened with
  training length (Phase 8 §8), so 41M tokens may not be the final word.
- A learned halting head for the LM (as in Phase 8 §10), or a cheaper decoding-free
  halting signal. §3 found no gain from the hand-set rules.
- Deep supervision on a random subset of token positions, which could cut the cost of
  the extra head further. §4 covered loop subsets only.
- Japanese text.
