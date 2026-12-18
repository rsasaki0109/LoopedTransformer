# Phase 8 — Looped Vision Transformer (CIFAR-10, CPU)

The question: does the looped core (prelude, one shared block applied T times, coda) carry
over from sequences to images? And does it give the same things there:
- accuracy per parameter;
- a loop count that can change at test time;
- per-image early exit.

The conclusions are in [What this says](#what-this-says). Sections 1–7 use 20-epoch
training, §8–9 use 60 epochs, and §10 adds a learned halting head on the 60-epoch models.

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

### 5. Closing the gap: deep supervision and mixed loop counts

§2–3 left a trade-off:
- `loop_T4` is the most accurate model, but works only at T≈4.
- `loop_rand` works at any T and can exit early, but loses 2.7 points.

Three more training schedules, all for the same model (prelude 1 + shared 1 + coda 1,
0.61M params), 2 seeds each, otherwise as §1:
- `loop_sup`: T=4. The loss is the mean of the classification losses after loops 1, 2,
  3 and 4; every loop's state goes through the coda and head (deep supervision).
- `loop_rand_ft`: T ~ U{1..7} for the first 80 % of steps, then T=4.
- `loop_mix`: per batch, T=4 with probability 0.5, otherwise T ~ U{1..7}.

Test accuracy (%) by loop count, mean of 2 seeds; T=4 per seed in brackets:

| Variant | T=1 | T=2 | T=3 | T=4 | T=6 | T=8 | T=12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` (§2) | 43.35 | 69.89 | 74.52 | **75.52** (75.82 / 75.22) | 74.67 | 72.48 | 67.67 |
| `loop_rand` (§2) | 71.29 | 72.76 | 72.85 | 72.82 (72.52 / 73.12) | 72.78 | 72.58 | 72.22 |
| `loop_sup` | **73.81** | 74.77 | 74.80 | 74.59 (74.76 / 74.42) | 74.08 | 73.52 | 72.48 |
| `loop_rand_ft` | 70.54 | 72.64 | 72.96 | 73.04 (72.64 / 73.44) | 72.86 | 72.76 | 72.16 |
| `loop_mix` | 70.49 | 73.31 | 73.66 | 73.87 (74.21 / 73.53) | 73.63 | 73.25 | 72.59 |

Early exit (max 4 loops), accuracy % / mean loops:

| τ | `loop_rand` | `loop_sup` | `loop_rand_ft` | `loop_mix` |
|---|---|---|---|---|
| 0.5 | 72.38 / 1.52 | **74.61 / 1.44** | 72.10 / 1.51 | 72.78 / 1.48 |
| 0.6 | 72.73 / 1.87 | 74.77 / 1.75 | 72.73 / 1.87 | 73.43 / 1.81 |
| 0.7 | 72.78 / 2.22 | 74.70 / 2.08 | 72.97 / 2.22 | 73.75 / 2.15 |
| 0.9 | 72.81 / 3.10 | 74.60 / 2.96 | 73.04 / 3.10 | 73.88 / 3.03 |

- **Deep supervision gives the best anytime model.**
  - `loop_sup` is 1.8 points above `loop_rand` at T=4 and 2.5 points above it at T=1.
  - It is 0.9 points below `loop_T4` at T=4, and peaks at T=2–3 rather than at its
    training T.
- **With `loop_sup`, early exit finally beats the plain small model on accuracy for
  compute, by a little.**
  - At τ=0.5 it uses 1.44 loops, i.e. 1 + 1.44 + 1 = 3.44 blocks on average, for 74.61 %
    (74.8 / 74.4).
  - `std_L3` uses 3 blocks for 74.15 % (74.19 / 74.12); both seeds of `loop_sup` are
    above both seeds of `std_L3`.
  - At exactly 3 blocks (T=1) `loop_sup` is 0.34 points below `std_L3`, at the same
    parameters.
  - So the gain is +0.46 points for 15 % more mean compute, from spending the extra loops
    only on the images that need them. As §4 measured, at batch 1 on CPU the per-loop
    decoding overhead can eat such a saving in wall-clock time; this table counts blocks,
    not milliseconds.
- **Mixing in fixed-T batches helps less:**
  - `loop_mix` recovers 1.05 of the 2.7 points.
  - Switching to T=4 for the last 20 % (`loop_rand_ft`) recovers 0.22.
- **Cost:** deep supervision decodes after every training loop. Its runs took 2.6 h
  instead of about 1.9 h for `loop_T4` under the same 4-process load, i.e. about +35 %.
  Different numbers of processes shared the CPU during parts of these runs, so this is
  approximate.

### 6. Batch-1 wall-clock of early exit, paired

§4 could not resolve differences below about 1 ms, because each setting was timed in its
own pass. Here every configuration runs on every image in a fresh random order, so the
timings are paired.

Setup:
- Seed-0 models, 1 thread, the first 5000 test images, on the idle machine.
- Results in `results/phase8_vit/b1c37d2713/inference_paired_s0.json`, from
  `benchmarks/vit_inference.py --paired`.
- Δ is the mean per-image time difference to `std_L3` with its 95 % interval.
- Accuracy here is on those 5000 images for seed 0 only, so it differs from the 2-seed,
  10k-image numbers above.

| Configuration | Blocks (mean) | Acc | Mean ms | Median ms | Δ vs `std_L3` [ms] |
|---|---:|---:|---:|---:|---:|
| `std_L3` | 3 | 74.32 % | 1.562 | 1.507 | 0 |
| `std_L6` | 6 | 73.86 % | 2.956 | 2.854 | +1.394 ± 0.008 |
| `loop_T4`, T=4 | 6 | 76.06 % | 2.807 | 2.689 | +1.245 ± 0.006 |
| `loop_rand`, T=4 | 6 | 73.04 % | 2.684 | 2.555 | +1.122 ± 0.007 |
| `loop_rand`, τ=0.7 | 4.23 | 72.96 % | 2.568 | 1.779 | +1.006 ± 0.036 |
| `loop_sup`, T=1 | 3 | 74.10 % | 1.393 | 1.321 | −0.169 ± 0.006 |
| `loop_sup`, T=2 | 4 | 75.26 % | 1.801 | 1.716 | +0.240 ± 0.007 |
| `loop_sup`, T=4 | 6 | 74.82 % | 2.619 | 2.490 | +1.057 ± 0.010 |
| `loop_sup`, τ=0.5 | 3.43 | 74.80 % | 1.778 | 1.350 | +0.216 ± 0.025 |
| `loop_sup`, τ=0.6 | 3.73 | 75.00 % | 2.051 | 1.389 | +0.489 ± 0.032 |
| `loop_sup`, τ=0.7 | 4.08 | 74.90 % | 2.355 | 1.587 | +0.793 ± 0.036 |

- **Each loop costs about 0.41 ms at batch 1** (`loop_sup` T=1 → T=4: +1.23 ms for 3
  loops).
- **Early exit costs more time than the loops it runs.**
  - `loop_sup` at τ=0.5 runs 1.43 loops on average. At 0.41 ms per loop that predicts
    about 1.57 ms; it took 1.78 ms.
  - The extra 0.2 ms is the decode (coda + head) after each loop and the per-loop
    confidence check.
  - `loop_rand` at τ=0.7 ran 44 % fewer loops than at T=4 and saved only 0.12 ms
    on average.
- **A fixed small loop count beats confidence-based exit here.**
  - `loop_sup` at fixed T=2 takes the same time as at τ=0.5 (1.80 vs 1.78 ms) and is
    more accurate (75.26 % vs 74.80 %).
  - Against `std_L3`, the same parameters, it is 0.94 points more accurate for 0.24 ms
    more (+15 %).
  - On the 2-seed, full-test numbers of §5 the same comparison is 74.77 % vs 74.15 %.
- The looped models at T=4 are 0.15–0.34 ms faster than `std_L6` at the same FLOPs.
  The interval excludes zero but the difference is small; weight reuse may help the
  cache slightly at batch 1.

### 7. Refining deep supervision

§5 left `loop_sup` 0.9 points below `loop_T4` at T=4. Two refinements, 2 seeds each,
otherwise as §5:
- `loop_sup_lin`: T=4; loop t's loss is weighted by t (1, 2, 3, 4), so later loops count
  more.
- `loop_sup_rand`: deep supervision over all loops of a random T ~ U{1..7} per batch.

Test accuracy (%) by loop count, mean of 2 seeds; T=2 and T=4 per seed in brackets:

| Variant | T=1 | T=2 | T=3 | T=4 | T=6 | T=8 | T=12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` (§2) | 43.35 | 69.89 | 74.52 | **75.52** (75.82 / 75.22) | 74.67 | 72.48 | 67.67 |
| `loop_sup` (§5) | **73.81** | 74.77 (74.95 / 74.60) | 74.80 | 74.59 (74.76 / 74.42) | 74.08 | 73.52 | 72.48 |
| `loop_sup_lin` | 73.05 | **75.05** (75.48 / 74.61) | **75.26** | 75.20 (75.66 / 74.73) | **74.90** | **74.19** | **73.07** |
| `loop_sup_rand` | 73.50 | 74.25 (74.31 / 74.20) | 74.14 | 73.81 (73.87 / 73.75) | 73.13 | 72.70 | 71.95 |

Early exit (max 4 loops), accuracy % / mean loops:

| τ | `loop_sup` | `loop_sup_lin` | `loop_sup_rand` |
|---|---|---|---|
| 0.5 | 74.61 / 1.44 | 74.43 / 1.44 | 74.11 / 1.45 |
| 0.7 | 74.70 / 2.08 | 75.15 / 2.08 | 73.92 / 2.13 |
| 0.9 | 74.60 / 2.96 | 75.19 / 2.96 | 73.81 / 3.00 |

- **Weighting later loops more recovers most of the gap.**
  - `loop_sup_lin` is 0.32 points below `loop_T4` at T=4 (75.20 vs 75.52), down from
    0.93 for `loop_sup`. The seeds overlap: 75.66 / 74.73 vs 75.82 / 75.22.
  - It keeps every T ≥ 2 usable: 75.05 % at T=2, against 69.89 % for `loop_T4`.
  - It is the best of all looped variants at every T from 2 to 12.
  - The price is T=1: 73.05 %, 0.76 below `loop_sup`.
- **Against the plain ViTs:**
  - `loop_sup_lin` at T=2 applies 4 blocks for 75.05 %.
  - `std_L3` (same parameters, 3 blocks) reaches 74.15 %, and `std_L6` (6 blocks, twice
    the parameters) 74.46 %.
- **Random T does not combine well with deep supervision.** `loop_sup_rand` is below
  `loop_sup` at every T ≥ 2, and peaks at T=2.
- Train time was 2.6 h per run for all three deep-supervised variants (4 processes on 4
  cores), against about 1.9 h for `loop_T4`.

### 8. Longer training: 60 epochs

All results above come from 7000 steps (about 20 epochs). To check whether the ranking
holds with longer training, four variants were trained for 21000 steps (about 60
epochs), with `--eval_every 1500` and otherwise the same settings.
- One seed (seed 0) only, so the comparison is with the seed-0 runs at 20 epochs.
- Results in `results/phase8_vit_long/b1c37d2713/*/result.json`.
- Each run resumed 2–7 times across container restarts. Train time: 2.8 h for `std_L3`,
  5.0–5.2 h for `std_L6` / `loop_T4`, 7.6 h for `loop_sup_lin`, mostly with 4 processes
  sharing 4 cores.

Test accuracy (%), seed 0:

| Variant | Params | Blocks applied | 20 epochs | **60 epochs** |
|---|---:|---:|---:|---:|
| `std_L3` | 0.61M | 3 | 74.19 | 80.22 |
| `std_L6` | 1.21M | 6 | 74.35 | 80.93 |
| `loop_T4` | 0.61M | 6 | 75.82 | 80.97 |
| `loop_sup_lin` (T=4) | 0.61M | 6 | 75.66 | **81.88** |

By loop count at 60 epochs (%):

| T | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` | 46.53 | 72.63 | 79.47 | **80.97** | 80.33 | 78.34 | 72.54 |
| `loop_sup_lin` | 78.50 | 81.14 | 81.73 | **81.88** | 81.56 | 80.82 | 79.45 |

Early exit at 60 epochs (max 4 loops), accuracy % / mean loops:

| τ | `loop_T4` | `loop_sup_lin` |
|---|---|---|
| 0.5 | 57.59 / 1.30 | 80.18 / 1.17 |
| 0.7 | 67.29 / 1.74 | 81.10 / 1.57 |
| 0.9 | 77.64 / 2.69 | 81.93 / 2.29 |

- **The lead of fixed-T looping over the same-FLOPs ViT disappears with longer
  training.**
  - `loop_T4` vs `std_L6`: +1.47 points at 20 epochs, +0.04 at 60 epochs.
  - It stays 0.75 points above `std_L3`, which has the same parameters.
- **Deep supervision weighted towards later loops becomes the best model.**
  - At 20 epochs `loop_sup_lin` was 0.16 points below `loop_T4` (seed 0).
  - At 60 epochs it is 0.91 points above `loop_T4` and 0.95 above `std_L6`, which has
    twice the parameters.
  - With this one seed, deep supervision looks like a regulariser that pays off with
    longer training.
- **The anytime property stays and becomes stronger.**
  - `loop_sup_lin` at T=2 (4 blocks) reaches 81.14 %, above `std_L6` at 6 blocks
    (80.93 %).
  - At T=1 (3 blocks) it reaches 78.50 %, 1.7 points below `std_L3` at 3 blocks.
  - With early exit at τ=0.9 it uses 2.29 loops on average for 81.93 %. §6 showed that
    on CPU at batch 1 a small fixed T is the better way to cash in such savings.
- `loop_T4` still works only near its trained T: 46.5 % at T=1, 72.5 % at T=12.
- **Limit: one seed.** The seed-to-seed spread at 20 epochs was up to 0.9 points
  (`loop_sup_lin` 75.66 / 74.73). The 3-seed check below revises the size of the lead.

#### 8b. Three seeds at 60 epochs, all four variants

Seeds 1 and 2 were added for all four 60-epoch variants, with the same settings (21000
steps). Each run resumed 2–7 times across container restarts. Train time per run:
2.4–2.7 h (`std_L3`), 4.4–5.1 h (`std_L6`, `loop_T4`), 7.3–7.6 h (`loop_sup_lin`), mostly
with 4 processes sharing 4 cores. Results in
`results/phase8_vit_long/b1c37d2713/<variant>__s{0,1,2}/result.json`.

Test accuracy (%) at 60 epochs (looped models at their trained T=4):

| Variant | Params | Blocks applied | seed 0 | seed 1 | seed 2 | **mean ± SD** |
|---|---:|---:|---:|---:|---:|---:|
| `std_L3` | 0.61M | 3 | 80.22 | 80.23 | 80.11 | **80.19 ± 0.07** |
| `std_L6` | 1.21M | 6 | 80.93 | 80.84 | 81.25 | **81.01 ± 0.22** |
| `loop_T4` | 0.61M | 6 | 80.97 | 80.91 | 80.92 | **80.93 ± 0.03** |
| `loop_sup_lin` | 0.61M | 6 | 81.88 | 81.51 | 81.42 | **81.60 ± 0.24** |

Paired differences per seed (points):

| Comparison | seed 0 | seed 1 | seed 2 | **mean** |
|---|---:|---:|---:|---:|
| `loop_T4` − `std_L6` (same FLOPs) | +0.04 | +0.07 | −0.33 | **−0.07** |
| `loop_T4` − `std_L3` (same params) | +0.75 | +0.68 | +0.81 | **+0.75** |
| `std_L6` − `std_L3` | +0.71 | +0.61 | +1.14 | **+0.82** |
| `loop_sup_lin` − `std_L6` | +0.95 | +0.67 | +0.17 | **+0.59** |
| `loop_sup_lin` − `loop_T4` | +0.91 | +0.60 | +0.50 | **+0.67** |

By loop count, 3-seed mean (%):

| T | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `loop_T4` | 41.18 | 72.38 | 79.66 | **80.93** | 80.08 | 77.71 | 72.12 |
| `loop_sup_lin` | 78.62 | 81.02 | 81.52 | **81.60** | 81.22 | 80.57 | 79.29 |

`loop_T4` at T=1 varies a lot between seeds (46.53 / 36.90 / 40.10).

Early exit (max 4 loops), 3-seed mean, accuracy % / mean loops:

| τ | `loop_T4` | `loop_sup_lin` |
|---|---|---|
| 0.5 | 49.74 / 1.23 | 80.14 / 1.17 |
| 0.7 | 59.96 / 1.60 | 81.09 / 1.55 |
| 0.9 | 73.22 / 2.46 | 81.62 / 2.25 |
| 0.99 | 80.93 / 3.99 | 81.60 / 3.99 |

- **Fixed-T looping ties the same-FLOPs ViT at 60 epochs:** `loop_T4` is 0.07 points
  below `std_L6` on average (two seeds slightly above, one 0.33 below). The 20-epoch
  lead (+1.47 on seed 0) does not survive longer training.
- **Per parameter it keeps a clear lead:** +0.75 over `std_L3` (same 0.61M parameters),
  on every seed (+0.68 to +0.81). That is almost as much as doubling the parameters
  (`std_L6` − `std_L3` = +0.82).
- **Linearly weighted deep supervision is the best model on every seed:** +0.59 over
  `std_L6` (twice the parameters, same FLOPs) and +0.67 over `loop_T4`. The lead over
  `std_L6` is smaller than seed 0 suggested (+0.95) and only +0.17 on seed 2.
- **Anytime use:** `loop_sup_lin` at T=2 (4 blocks) ties `std_L6` at 6 blocks (81.02 vs
  81.01 %), and at T=1 (3 blocks) is 1.6 points below `std_L3`. Early exit at τ=0.9
  matches its T=4 accuracy at 2.25 loops. `loop_T4` is usable only at T=3–6.
- Limits: 3 seeds, one width (d=128), 60 epochs, CIFAR-10 only.

### 9. Wider model: d=192 (60 epochs)

To check whether the lead of `loop_sup_lin` over `std_L6` holds for a wider model, both
were trained at d=192 with 6 heads (head size 32 as before), 21000 steps, seeds 0 and 1,
otherwise the same settings. Results in `results/phase8_vit_d192/b1c37d2713/`. Each run
resumed 8 (`std_L6`) or 13 (`loop_sup_lin`) times; train time 8.3 h and 12.6 h, mostly
with 4 processes sharing 4 cores. (`--heads` is now passed on by `--sweep`; all earlier
runs used the default of 4 heads.)

Test accuracy (%) at 60 epochs, seeds 0 and 1 (d=128 rows are the same seeds from §8b):

| Width | Variant | Params | seed 0 | seed 1 | **mean** |
|---|---|---:|---:|---:|---:|
| d=128 | `std_L6` | 1.21M | 80.93 | 80.84 | **80.88** |
| d=128 | `loop_sup_lin` (T=4) | 0.61M | 81.88 | 81.51 | **81.69** |
| d=192 | `std_L6` | 2.69M | 81.33 | 81.83 | **81.58** |
| d=192 | `loop_sup_lin` (T=4) | 1.36M | 81.86 | 81.63 | **81.74** |

`loop_sup_lin` − `std_L6`: +0.95 / +0.67 (mean +0.81) at d=128, +0.53 / −0.20 (mean
+0.16) at d=192.

`loop_sup_lin` at d=192 by loop count, mean of 2 seeds (%):

| T | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d=192 | 79.30 | 81.32 | 81.65 | **81.74** | 81.53 | 81.01 | 79.74 |
| d=128 (same seeds) | 78.75 | 81.10 | 81.68 | **81.69** | 81.27 | 80.52 | 79.24 |

Early exit at d=192 (max 4 loops), mean of 2 seeds, accuracy % / mean loops: τ=0.5
80.32 / 1.13, τ=0.7 81.44 / 1.45, τ=0.9 81.75 / 2.10.

- **The lead over the same-FLOPs ViT shrinks with width:** from +0.81 to +0.16 points,
  and on seed 1 `std_L6` is ahead (−0.20). At d=192 the two are within seed noise.
- **Widening helps `std_L6` (+0.70) but hardly `loop_sup_lin` (+0.05).** The
  d=128 `loop_sup_lin` (0.61M parameters) is level with the d=192 `std_L6` (2.69M):
  81.69 vs 81.58 on the same seeds. With this training budget the looped model seems to
  reach the accuracy limit of the setup at a smaller size, so its edge is clearest in
  accuracy per parameter, not at the top end.
- At d=192 `loop_sup_lin` at T=2 (4 blocks) gives 81.32 %, slightly below `std_L6` at 6
  blocks (81.58 %); early exit at τ=0.9 matches its T=4 accuracy at 2.10 loops.
- Limits: 2 seeds, 60 epochs, CIFAR-10; d=192 `std_L3` / `loop_T4` were not run.

### 10. A learned halting head (`scripts/halting_vit.py`)

§§4–9 stop an image at the first loop whose softmax confidence reaches τ. Here a small
learned halting head replaces that score, on the frozen 60-epoch models (d=128: 3 seeds
of `loop_sup_lin` and `loop_T4`; d=192: 2 seeds of `loop_sup_lin`).
- After every loop t = 1..4 the coda and head are run, as in real early exit, and the
  pooled feature z_t and logits are recorded for the validation split (5k, never used in
  training) and the test split (10k).
- The head is an MLP (one hidden layer of 64) trained with BCE on the validation split
  to predict "loop t is correct" (4000 images train it, 1000 pick the epoch).
  - `head_stats` (705 parameters): max softmax, top-1 − top-2 margin, entropy, whether
    the argmax equals the previous loop's, cosine change of z_t, one-hot of t.
  - `head_full` (8.9k parameters at d=128): the same plus z_t itself.
- Each rule stops at the first loop with score ≥ τ (else loop 4). A dense τ sweep gives
  an accuracy / mean-loops curve, read off at fixed mean loop counts by linear
  interpolation. The head's cost (≤ 9k multiply-adds) is negligible next to a loop; batch-1
  timing was not measured here.
- Results in `results/phase8_halting/b1c37d2713/halting.json` (test split, means over
  seeds).

Test accuracy (%) at a given mean number of loops:

| Model | Rule | 1.25 | 1.5 | 1.75 | 2.0 | 2.5 | 3.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| `loop_sup_lin` d=128 | softmax | **80.47** | **81.02** | **81.41** | **81.53** | **81.59** | 81.60 |
| | head_stats | 80.32 | 80.96 | 81.37 | 81.50 | 81.58 | 81.60 |
| | head_full | 80.06 | 80.84 | 81.26 | 81.46 | 81.60 | 81.59 |
| `loop_sup_lin` d=192 | softmax | **80.96** | **81.48** | 81.61 | **81.77** | 81.69 | 81.73 |
| | head_stats | 80.75 | 81.45 | **81.62** | 81.72 | 81.69 | 81.73 |
| | head_full | 80.61 | 81.26 | 81.55 | 81.62 | **81.74** | 81.73 |
| `loop_T4` d=128 | softmax | 50.66 | 57.77 | 63.32 | 67.77 | 74.17 | 77.92 |
| | head_stats | 51.52 | 60.25 | 66.89 | 71.72 | 78.20 | 80.54 |
| | head_full | **53.76** | **62.97** | **69.34** | **73.81** | **79.01** | **80.64** |

For reference, fixed loop counts: `loop_sup_lin` d=128 T=1/2/3/4 = 78.62 / 81.02 / 81.52 /
81.60; `loop_T4` = 41.18 / 72.38 / 79.66 / 80.93.

Other rules (mean of seeds), accuracy % / mean loops:
- `agree` (stop once the argmax repeats): `loop_sup_lin` d=128 81.14 / 2.10, d=192
  81.45 / 2.10, `loop_T4` 77.01 / 2.62. Always below the softmax curve at the same
  loops for `loop_sup_lin`.
- `oracle` (stop at the first correct loop; not a usable rule): 85.60 / 1.10 (d=128),
  85.89 / 1.09 (d=192), 87.24 / 1.59 (`loop_T4`).

AUROC of the score for "loop t is correct", loops 1–4: `loop_sup_lin` d=128 softmax
0.829 / 0.842 / 0.849 / 0.852, head_stats 0.829 / 0.847 / 0.852 / 0.854; `loop_T4`
softmax 0.659 / 0.788 / 0.837 / 0.853, head_full 0.778 / 0.821 / 0.840 / 0.841.

- **For the deep-supervised model a learned head does not help.** Softmax confidence is
  as good or better at every budget. Per seed, `head_stats` − softmax is −0.10 to −0.01
  at 1.5 loops and −0.07 to −0.01 at 2.0. Deep supervision already makes every loop's
  softmax a calibrated exit score; a 5k-image head finds nothing to add.
- **For the fixed-T model it helps a lot, but does not rescue it.** `head_full` beats
  softmax on every seed and budget: +5.2 to +6.0 points at 1.5–2.0 loops on average
  (per seed +2.3 to +8.0), mostly through a much better score at loop 1 (AUROC 0.78 vs
  0.66). Still, `loop_T4` with the head stays
  far below `loop_sup_lin` with plain softmax (73.8 % vs 81.5 % at 2 loops).
- **Per-image exit uses loops better than a fixed T for the deep-supervised model:**
  81.53 % at 2.0 loops on average against 81.02 % at a fixed T=2 (d=128). §6 showed that
  on CPU at batch 1 this did not turn into measured time, because decoding after every
  loop costs time; that is unchanged here.
- The oracle (85.6 % at 1.1 loops) shows that most of the gap is not in the stopping rule
  but in images that no loop gets right with a confident score. With 5k labelled images,
  neither head closes it.

## What this says

The most trustworthy numbers are the 60-epoch runs (§8b: 3 seeds; §9: 2 seeds at
d=192). The 20-epoch results (§§1–7) are from short, unconverged training. Where they
disagree, the 60-epoch runs are the ones to go by.

- **Per parameter, the looped ViT wins; per FLOP, only with deep supervision, and the
  edge shrinks with width.**
  - Fixed T=4 (prelude + 1 shared block × 4 + coda, 0.61M) at 60 epochs:
    - +0.75 points over the 3-block ViT with the same parameters (80.93 vs 80.19 %), on
      every seed. That is almost what doubling the parameters gives (+0.82).
    - Ties the 6-block ViT with the same FLOPs (80.93 vs 81.01 %).
    - At 20 epochs it led that ViT by 1.1 points (2 seeds), so short training
      overstated the per-FLOP gain.
  - With deep supervision weighted towards later loops (`loop_sup_lin`, §7), it is the
    best model at d=128 on every seed: 81.60 %, +0.59 over the 6-block ViT with twice
    the parameters.
  - At d=192 (§9) that lead is +0.16 and within seed noise. Widening helped the
    standard ViT (+0.70) but hardly the looped one (+0.05). The d=128 looped model
    (0.61M) is level with the d=192 standard ViT (2.69M).
- **One trained model can serve several compute budgets, but only if it is trained for
  that.**
  - Trained at a fixed T, the model is usable only near that T (60 epochs: 41 % at T=1,
    72 % at T=12, 80.9 % at T=4).
  - Random-T training makes every T usable but costs 2.7 points at the best T (20
    epochs).
  - Deep supervision weighted towards later loops keeps the best-T accuracy and makes
    smaller T usable. At 60 epochs: 78.6 % at T=1 and 81.0 % at T=2, which ties the
    6-block ViT, against 81.6 % at T=4.
  - No model gains from more loops than it was trained with.
- **Per-image early exit: the score is not the bottleneck, the CPU cost of exiting is.**
  - For the deep-supervised model, softmax confidence is already a good exit score.
    - 60 epochs: 81.5 % at 2.0 loops on average, against 81.0 % at a fixed T=2.
    - A learned halting head (§10) did not improve on it.
    - The head helps a model trained without deep supervision a lot (+5 to +6 points
      at equal loops), but that model stays far behind.
  - Measured at batch 1 on CPU (§6), decoding after every loop costs more than the
    saved loops. So a small fixed T per deployment was faster than per-image exit at
    equal accuracy.
- **On CPU the looped ViT runs at the speed of the standard ViT with the same FLOPs.**
  - The gain is in parameters and memory, not speed.
  - Deep supervision costs training time, from decoding every loop:
    - about +35 % at 20 epochs;
    - +52 to +66 % in the 60-epoch runs, whose machine load varied, so this range is
      only rough.

## Not done yet

- Longer training (beyond 60 epochs), more seeds at d=192, and widths above 192.
- A halting head trained on more data (here only the 5k validation split), or trained
  jointly with the model.
- Loop embeddings.
- ImageNet-scale data.
- Per-token (rather than per-image) adaptive depth.
- Batch-1 timing that avoids decoding after every loop (e.g. deciding the exit from the
  core state), which §6 identified as the cost that cancels the saved loops.

## Browser demo

`loop_sup_lin` (d=128, 60 epochs, seed 0) runs in the browser on the phone or PC camera, with per-loop predictions and confidence early exit: [demo/looped-vit-camera](demo/looped-vit-camera/). Export: `scripts/export_vit_demo.py` (fp16 weights; CIFAR-10 test accuracy with fp16 weights 0.7849 / 0.8115 / 0.8173 / 0.8187 at 1–4 loops, early exit τ=0.9 with at most 4 loops 0.8192 at 2.29 loops on average). The JS checks and speed are in the demo README.
