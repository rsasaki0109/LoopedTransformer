# Phase 8 — Looped Vision Transformer (CIFAR-10, CPU)

The question: does the looped core (prelude, one shared block applied T times, coda) carry
over from sequences to images? And does it give the same things there:
- accuracy per parameter;
- a loop count that can change at test time;
- per-image early exit.

All numbers below were measured on CPU. Each model was trained in one process with 1
thread, 4 processes in parallel, on a 4-core Intel Xeon @ 2.30 GHz (machine `b1c37d2713`).

## Setup

**Model** (`src/looped_transformer/vision/`)
- The ViT is the existing standard / looped core with two different ends:
  - input: 4×4 patches (64 tokens for 32×32) → linear → + learned position embedding;
  - output: final norm → mean over tokens → linear (10 classes).
- d=128, 4 heads, MLP 4×, no class token, no dropout. Input injection `add` (as in the
  sequence models), no loop embedding.

| Variant | Blocks applied | Distinct blocks | Params |
|---|---:|---:|---:|
| `std_L6` | 6 | 6 | 1.21M |
| `std_L3` | 3 | 3 | 0.61M |
| `loop_T4` = prelude 1 + shared 1 × 4 + coda 1 | 6 | 3 | 0.61M |
| `loop_rand`: same model, T ~ U{1..7} per batch in training (mean 4) | 6 at T=4 | 3 | 0.61M |

So `loop_T4` matches the FLOPs of `std_L6` and the parameters of `std_L3`.

**Data**
- CIFAR-10, 45k train, 5k validation (a fixed split of the training set), 10k test.
- Augmentation: random crop (4-pixel padding) and horizontal flip.

**Training** (`scripts/train_vit.py`)
- AdamW (lr 1e-3, wd 0.05), OneCycle with 5 % warm-up, label smoothing 0.1, batch 128.
- 7000 steps, about 20 epochs. That is short for a ViT on CIFAR-10, so the accuracies
  below are not converged.
- 2 seeds per variant. All test numbers are from the last step; no checkpoint was
  selected on validation.
- Runs resumed from step checkpoints 1–2 times across container restarts.
- Train time per run: 1.0 h for `std_L3`, 1.9 h for the others, with 4 runs sharing the
  CPU.

## Results

### 1. Accuracy at the same FLOPs and the same parameters

Results in `results/phase8_vit/b1c37d2713/*/result.json`. Test accuracy, mean of 2 seeds,
seeds in brackets.

| Variant | Params | Blocks applied | Test acc |
|---|---:|---:|---:|
| `std_L6` | 1.21M | 6 | 74.46 % (74.35 / 74.57) |
| `std_L3` | 0.61M | 3 | 74.15 % (74.19 / 74.12) |
| **`loop_T4`** | 0.61M | 6 | **75.52 %** (75.82 / 75.22) |
| `loop_rand` (T=4) | 0.61M | 6 | 72.82 % (72.52 / 73.12) |

- **`loop_T4` beats both references:**
  - +1.06 points over `std_L6` at the same FLOPs and half the parameters;
  - +1.37 points over `std_L3` at the same parameters.
  - Both seeds of `loop_T4` are above both seeds of either standard model.
- **Training with a random loop count costs 2.7 points** at T=4 (`loop_rand` vs `loop_T4`).
- `std_L6` is only 0.31 points above `std_L3`. In this short training, extra distinct
  depth bought little, while extra applications of a shared block did.

### 2. Changing the loop count at test time

Test accuracy (%), mean of 2 seeds:

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` | 43.35 | 69.89 | 74.52 | **75.52** | 75.36 | 74.67 | 72.48 | 69.90 | 67.67 |
| `loop_rand` | 71.29 | 72.76 | **72.85** | 72.82 | 72.78 | 72.78 | 72.58 | 72.34 | 72.22 |

- **`loop_T4` works only near the trained loop count.**
  - It peaks at T=4.
  - It loses 1 point at T=3 and 32 points at T=1.
  - Extra loops degrade it slowly: −7.9 points at T=12.
- **`loop_rand` is almost flat.** It reaches 71.3 % after one loop, peaks at T=3, and
  loses 0.6 points by T=12.
  - Even at T=12 it is below `loop_T4` at T=3–6.
  - Neither model gains from more loops than trained. Test-time scaling of the kind the
    looped models showed on algorithmic tasks did not appear here.

### 3. Per-image early exit

Each image stops at the first loop whose softmax confidence is ≥ τ; otherwise it runs to
the maximum loop count. The table gives test accuracy (%) and mean loops, mean of 2 seeds,
computed from the per-loop logits of the full test set.

| τ | `loop_T4`, max 4 | `loop_rand`, max 4 | `loop_rand`, max 12 |
|---|---|---|---|
| 0.5 | 48.74 % / 1.17 | 72.38 % / 1.52 | 72.33 % / 2.54 |
| 0.7 | 57.03 % / 1.56 | **72.78 % / 2.22** | 72.37 % / 5.09 |
| 0.9 | 67.49 % / 2.37 | 72.81 % / 3.10 | 72.21 % / 8.42 |
| 0.99 | 75.35 % / 3.93 | 72.82 % / 3.99 | 72.22 % / 11.96 |
| (fixed T=4) | 75.52 % / 4 | 72.82 % / 4 | — |

- **`loop_T4` cannot exit early.** Its early loops are confidently wrong: at τ=0.9 it uses
  2.37 loops and loses 8 points.
- **`loop_rand` can:**
  - At τ=0.7 it uses 2.22 loops instead of 4, at 72.78 % vs 72.82 %.
  - That is 44 % fewer core loops at a 0.04-point cost.
- **Even so, early exit does not beat a plain small model.**
  - `loop_rand` at τ=0.7 applies on average 1 + 2.22 + 1 = 4.2 blocks for 72.8 %.
  - `std_L3` applies 3 blocks for 74.2 %.
  - On this accuracy-for-compute trade-off the random-depth looped model loses at every
    point of this table.

### 4. CPU inference

Results in `results/phase8_vit/b1c37d2713/inference_s0.json`, from
`benchmarks/vit_inference.py`.
- Seed-0 models on the idle machine.
- 5 interleaved rounds. Batch 1: median of 30 calls per round. Batch 256: median of 3
  calls per round.
- Table: median over rounds; batch-1 min–max over rounds in brackets.

| Model | 1 thread, batch 1 [ms] | 1 thread, batch 256 [img/s] | 4 threads, batch 1 [ms] | 4 threads, batch 256 [img/s] |
|---|---:|---:|---:|---:|
| `std_L3` | 1.71 (1.52–1.92) | 650 | 1.16 (0.88–1.32) | 1938 |
| `std_L6` | 3.24 (2.52–3.76) | 336 | 2.25 (1.85–2.41) | 1007 |
| `loop_T4` @T=1 | 1.36 (1.32–2.06) | 670 | 1.24 (1.19–1.29) | 1835 |
| `loop_T4` @T=2 | 1.96 (1.72–2.55) | 537 | 1.58 (1.25–1.83) | 1567 |
| `loop_T4` @T=4 | 2.61 (2.49–3.21) | 335 | 2.56 (2.20–2.84) | 1010 |
| `loop_T4` @T=8 | 4.74 (4.27–6.48) | 206 | 3.41 (3.07–3.94) | 583 |

- **Throughput follows FLOPs.**
  - `loop_T4` at T=4 and `std_L6` run at the same rate: 335 vs 336 img/s on 1 thread,
    1010 vs 1007 on 4 threads.
  - Weight sharing gives no batch speed-up here, the same finding as for the sequence
    models.
- **The batch-1 latency differences are within the spread between rounds.** The ranges
  of `loop_T4`@T4 and `std_L6` overlap at both thread counts.

**Real batch-1 early exit** (1 thread, first 1000 test images, seed 0). The model decodes
(coda + head) after every loop and stops at confidence ≥ τ:

| Model, setting | Acc | Mean loops | Mean ms / image |
|---|---:|---:|---:|
| `loop_rand`, fixed T=4 | 72.7 % | 4.00 | 3.37 |
| `loop_rand`, τ=0.7, max 4 | 72.6 % | 2.31 | 3.24 |
| `loop_rand`, τ=0.8, max 4 | 72.7 % | 2.68 | 3.28 |
| `loop_rand`, τ=0.9, max 4 | 72.7 % | 3.15 | 4.29 |
| `loop_T4`, fixed T=4 | 75.4 % | 4.00 | 4.07 |
| `loop_T4`, τ=0.9, max 4 | 66.7 % | 2.45 | 2.66 |

- **The loops saved by early exit did not show up as wall-clock time.**
  - At τ=0.7, `loop_rand` ran 42 % fewer loops but took 3.24 vs 3.37 ms per image.
  - Decoding after every loop adds one coda block and the head per loop.
- **This timing is noisy:** the two "fixed T=4" rows are the same architecture and differ
  by 0.7 ms. Differences below about 1 ms in this table are not resolved.

## What this says

- **A looped ViT is more accurate per parameter, and also per FLOP, in this setting.**
  - Prelude + 1 shared block × 4 + coda reaches 75.5 % on CIFAR-10, against 74.5 % for a
    6-block ViT with twice the parameters and the same FLOPs, and 74.2 % for a 3-block
    ViT with the same parameters.
  - Seeds agree.
  - Limits: 20 epochs (not converged), d=128, 2 seeds. Longer training may change the
    ranking, as it did for the depth decoders in §7C of Phase 7.
- **The test-time loop count is not free.**
  - Trained at a fixed T, the model is good only near that T.
  - Trained at a random T, it is usable at any T, from 71.3 % at T=1, but it loses 2.7
    points at its best.
  - Neither gains from more loops than trained.
- **Per-image early exit works only with random-depth training.** Even then it is
  dominated by a plain 3-block ViT on accuracy for compute, and at batch 1 on CPU the
  saved loops did not show up as measured time.
- **On CPU, the looped ViT runs at the speed of the standard ViT with the same FLOPs.**
  The gain is in parameters and memory, not speed.

## Not done yet

- Longer training (100+ epochs) and larger width.
- Random depth only in part of training, or intermediate supervision, to close the
  2.7-point gap.
- A learned halting head instead of softmax confidence.
- Loop embeddings.
- ImageNet-scale data.
- Per-token (rather than per-image) adaptive depth.
