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

## What this says

- **Looping a block is a weak substitute for distinct blocks in language modelling.**
  At the same parameters it helps (−0.031 loss), but the same FLOPs spent on distinct
  blocks help three times more. The per-FLOP tie seen for images does not carry over.
- **The anytime property carries over, the accuracy gain of deep supervision does not.**
  - Deep supervision makes every loop count from 1 to 8 usable (1.84 → 1.76 → 1.84).
  - It no longer improves the best loss, and it doubles training time because the
    vocabulary projection runs after every loop.
- **Limits:**
  - 2 seeds, one width (d=256), one data budget (41M tokens, under one epoch), context
    256, one tokenizer;
  - no per-token early exit and no KV-cache decoding speed measured here.

## Not done yet

- Longer training and larger models. The ViT per-FLOP gap closed or opened with
  training length (Phase 8 §8), so 41M tokens may not be the final word.
- Per-token adaptive depth at generation time with the KV cache of Phase 7 (does the
  deep-supervised model allow fewer loops on easy tokens?).
- Cheaper deep supervision: a loss after only some loops, or a smaller vocabulary.
- Japanese text.
