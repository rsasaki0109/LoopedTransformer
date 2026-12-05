# Phase 1 report — looped Transformers on a CPU budget

Every number below was measured on one machine. Raw per-run JSON/CSV is in `results/`; the
tables in each sweep's `summary.md` are produced by `scripts/aggregate.py`. Nothing in this
report comes from an experiment that was not run.

**Seeds.** Most comparisons use 2 seeds and some use 1 (each table says so). Results are
often **bimodal across seeds**, so means over 2 seeds hide a lot: read the per-seed values
in `runs.csv` and the faint per-seed markers in the plots.

## Setup

| | |
|---|---|
| Machine | `b1c37d2713`: Intel Xeon @ 2.30 GHz, 4 logical CPUs, AVX-512 / AMX / BF16 / VNNI, L2 2 MB/core, **L3 504 MB**, 15 GB RAM |
| Software | PyTorch 2.15.0+cpu, Python 3.13 |
| Not available | RAPL energy counters and `perf` cache-miss counters (container); **not reported** |
| Default model | d_model 128, 4 heads, d_ff 512, pre-norm, RoPE, bidirectional, output-slot task format |
| Default training | AdamW lr 1e-3, warmup 100, cosine decay, batch 64, 1,500 steps, 1 thread per run, 4 runs in parallel |
| Evaluation | exact-match (sequence) accuracy on 1,024 fixed samples per difficulty *n*, identical for all models; *n* beyond the training range tests length generalisation |

### Models

| Name | Structure | Params (non-embedding ≈) | FLOPs / forward |
|---|---|---|---|
| `std_L1` | 1 layer | 0.2 M | 1× |
| `std_L8` | 8 distinct layers | 1.59 M | 8× |
| `loop_1x8` | 1 shared layer × 8 loops, input re-injected (add) each loop, no loop embedding | 0.2 M | 8× |
| `ut_1x8` | Universal-Transformer-style: 1 shared layer × 8, sinusoidal loop-step signal, **no** input injection | 0.2 M | 8× |

* **Same parameters:** `loop_1x8` vs `std_L1`.
* **Same FLOPs:** `loop_1x8` vs `std_L8`. Measured FLOPs per forward match within 1%
  (`flops_per_forward_measured`).

---

## 1. Main comparison: 7 tasks × 4 models × 2 seeds (`results/phase1_main`)

Exact-match accuracy at the largest training difficulty (ID) and beyond it (OOD), mean over
2 seeds; per-seed values in brackets where they diverge.

| Task (train *n* ≤) | std_L1 | std_L8 | loop_1x8 | ut_1x8 |
|---|---|---|---|---|
| copy (16) ID / 2× length | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| reverse (16) ID | 0.00 | **0.97** | 0.48 [0.95, 0.00] | 0.00 |
| addition (8) ID | 0.66 | **1.00** | **1.00** | 0.48 [0.96, 0.00] |
| addition *n*=12 / *n*=16 (OOD) | 0.10 / 0.00 | 0.35 / 0.00 | 0.22 / 0.00 | 0.46 / **0.40** [0.80, 0.00] |
| parity (16) ID | 0.54 | 0.50 | 0.57 | 0.50 |
| pointer chasing (4) ID | 0.22 | 0.21 | 0.21 | 0.11 |
| associative recall (8) ID | 0.28 | 0.28 | 0.27 | 0.23 |
| graph reachability (8) ID | 0.50 | 0.50 | 0.50 | 0.50 |

Chance levels: parity and reachability 0.5; recall 0.1; pointer chasing 1/16.

Plot: `results/phase1_main/plots/length_generalisation.png`.

**Findings**

1. **Same parameters: the looped model clearly beats 1 layer.** Addition 1.00 vs 0.66;
   reverse 0.48 vs 0.00. Re-using one layer 8× buys what extra depth buys.
2. **Same FLOPs: looped matches the deep model on addition with 1/8 of the parameters**
   (0.996 vs 0.997, 202K vs 1.59M). It is **worse and unstable on reverse** (one seed 0.95,
   one 0.00, against 0.97 for both `std_L8` seeds).
3. **Neither the looped nor the deep model generalises past the training length**, except
   `ut_1x8` seed 0 on addition (0.80 at 2× length). Section 4 isolates the cause.
4. **4 of 7 tasks were learned by no model at this budget**: parity, pointer chasing,
   associative recall and graph reachability. Reachability sits exactly at loss 0.693
   (constant prediction). These tasks have a single answer token per example. Section 6
   shows that 4× more training does not help.
5. **Costs.**
   * Training: `loop_1x8` 223 s vs `std_L8` 241 s.
   * Latency at batch 1: 2.7 vs 3.1 ms, measured inside training runs under contention.
   * Peak training RSS: about 500 MB for both.
   * At the same FLOPs, sharing weights saves parameters, not compute time.

### Position ids matter more than the architecture (`results/pilots/positions`, 1 seed)

With standard absolute positions, addition in the output-slot format was **not learned at
all** by either `std_L8` or `loop_1x8` (0.000 at all *n*). Restarting position ids at 0 for
each operand ("segment" / Abacus-style, McLeish et al. 2024) gives 0.995 / 0.994 at *n*=8
with everything else the same. All addition and copy runs in this report use segment
positions.

---

## 2. Test-time loop count and adaptive halting (`results/phase1_loops`, 2 seeds)

Models: `loop_1x{1,2,4,16}` (trained at a fixed loop count), and `loop_1x8_rand`, trained
with a loop count drawn uniformly from 1–12 each step. Each model is evaluated at 1–32
loops.

| Addition, *n*=8 | trained loops | at trained loops | best other count | at 2× trained |
|---|---|---|---|---|
| loop_1x1 | 1 | 0.66 | 0.01 (2) | 0.01 (2) |
| loop_1x2 | 2 | 0.97 | 0.00 | 0.00 (4) |
| loop_1x4 | 4 | **1.00** | 0.04 (8) | 0.04 (8) |
| loop_1x16 | 16 | 0.93 | 0.52 (12) | 0.02 (32) |
| **loop_1x8_rand** | 1–12 | **0.99** (8) | 0.98–0.99 for 2–32 loops (0.28 at 1) | 0.99 (16) |

* **Fixed-depth training produces a sharp optimum**: accuracy collapses with more *or*
  fewer loops than were trained. Extra test-time compute does not help these models.
  The same holds for `loop_1x8` in phase1_main: 0.996 at 8 loops, 0.90 at 12, 0.47 at 16.
* **Random-depth training makes the model robust to the loop count** on addition.
  Accuracy is flat from 2 to 32 loops, with no loss at the trained setting.
* **On reverse, random depth failed** (0.06 at *n*=16, both seeds). Fixed depth worked
  only with enough loops: `loop_1x16` 0.91; `loop_1x4` 0.09 vs `std_L4` 1.00 at the same
  FLOPs; `std_L2` 0.91.

Plot: `results/phase1_loops/plots/test_time_loops.png`.

### Adaptive halting

Each sample stops on its own, and halted samples leave the batch. Maximum 32 loops.
Accuracy and mean loops used are at the largest training *n*.

| Model | hidden-state Δ < 0.01 | output KL < 0.001 | confidence > 0.95 |
|---|---|---|---|
| addition loop_1x8_rand | 0.99 @ 32.0 loops | 0.99 @ 4.2 | **0.995 @ 3.4** |
| addition loop_1x4 | 0.00 @ 32.0 | 0.14 @ 26.5 | 0.98 @ 4.0 |
| addition loop_1x16 | 0.02 @ 32.0 | 0.63 @ 20.3 | 0.66 @ 17.1 |
| reverse loop_1x16 | 0.83 @ 32.0 | 0.90 @ 12.7 | 0.87 @ 17.3 |

* **Adaptive halting only paid off with the random-depth model.** Using the confidence
  criterion it kept 99.5% accuracy with **3.4 instead of 8 loops on average (2.4× less
  compute)**.
* **Hidden-state convergence never triggered** in any model: none of them reaches a fixed
  point, so every sample ran to the 32-loop cap. For fixed-depth models that overshoot
  destroys accuracy.
* **The halting criterion has to match how the model was trained.** Fixed-depth models
  are only safe at their training depth.

---

## 3. Same wall-clock: 150 s of training each (`results/phase1_same_time`, 2 seeds)

The learning-rate schedule decays over the time budget. Runs used 4 parallel
single-thread jobs.

| Addition, *n*=8 | std_L1 | std_L4 | std_L8 | loop_1x4 | loop_1x8 |
|---|---|---|---|---|---|
| Steps done | 7,124 | 1,713 | 863 | 1,857 | 957 |
| Accuracy | 0.98 | **1.00** | 0.97 | 0.99 | 0.90 |

At equal wall-clock **the looped model has no advantage**. Its time per step equals that of
a deep model with the same FLOPs. Given time, a 1-layer model reaches 0.98 on addition.

Pointer chasing stayed near 0.19–0.23 for every model.

---

## 4. What makes the Universal Transformer generalise to longer inputs? (`results/phase1_addition_seeds`, 6 seeds)

`ut_1x8` differs from `loop_1x8` in two switches: a sinusoidal loop-step embedding, and no
input injection. Each switch was ablated separately.

| Addition, 6 seeds | loop embedding | input injection | *n*=8 (ID) | *n*=16 (2× length) | seeds with *n*=16 ≥ 0.15 |
|---|---|---|---|---|---|
| std_L8 | n/a | n/a | 0.997 | 0.000 | 0/6 |
| loop_1x8 | none | add | 0.995 | 0.002 | 0/6 |
| loop_1x8_noinj | none | none | 0.991 | 0.001 | 0/6 |
| **loop_1x8_inj_sin** | sinusoidal | add | 0.931 | **0.481** (per seed 0.98, 0.15, 0.91, 0.36, 0.00, 0.48) | **5/6** |
| ut_1x8 | sinusoidal | none | 0.376 | 0.169 | 2/6 |

* **The loop-step embedding is what enables length generalisation.** With it, 5/6 seeds
  solve 2×-length addition partially, up to 98%. Without it, 0/12 do.
* **Input injection is what makes training reliable.** Without it, the UT trains fully in
  only 2/6 seeds (ID accuracy per seed: 0.96, 0.00, 0.98, 0.31, 0.00, 0.00). With injection plus the
  embedding, 5/6 seeds reach at least 0.98 in distribution; seed 4 reaches 0.62.
* Removing injection alone, with no embedding, changes nothing (0.991 vs 0.995).

The combination `inj_sin` is the best configuration found in Phase 1. Variance across
seeds remains large.

---

## 5. Memory-efficient training (`results/phase1_memory`, addition, batch 128, 1,500 steps, 1 seed)

Memory is the training peak RSS minus the RSS before the model was built; the PyTorch
runtime adds about 230 MB on top.

| Model | Params | Memory (MB) | Train time (s) | *n*=8 | *n*=12 |
|---|---|---|---|---|---|
| std_L8 | 1.59 M | 458 | 479 | 0.98 | 0.27 |
| std_L8 + grad checkpointing | 1.59 M | 203 | 568 | 0.98 | 0.27 |
| loop_1x8 | 0.20 M | 460 | 439 | **1.00** | 0.41 |
| **loop_1x8 + per-loop checkpointing** | 0.20 M | **183** | 546 | **1.00** | 0.41 |
| loop_1x8, backprop through last 4 loops only | 0.20 M | 277 | 310 | 0.80 | 0.21 |
| loop_1x8, backprop through last 2 loops only | 0.20 M | 201 | 224 | 0.00 | 0.00 |
| loop_d256_1x8 + checkpointing | 0.80 M | 308 | 1,421 | **1.00** | **0.92** |

* **Activation memory, not weights, dominates training memory here.** Weight sharing
  alone does not reduce peak RSS (460 vs 458 MB).
* **Per-loop gradient checkpointing cut memory by 60% for 24% more time, with
  identical losses and accuracies (deterministic recomputation).** It is the clear recommendation.
* **Truncated BPTT trades accuracy for memory badly at this scale.** Backpropagating
  through the last 2 of 8 loops failed completely.
* At d=256 with checkpointing, the looped model (0.8 M params) used 308 MB and reached
  0.92 at *n*=12, the best 1.5×-length result in this sweep. Its training took 3× longer.

---

## 6. Is "unlearned" just "undertrained"? (`results/phase1_long_budget`, 6,000 steps, 1 seed)

| Task, ID *n* | 1,500 steps (main, std_L1 / std_L8 / loop_1x8) | 6,000 steps |
|---|---|---|
| pointer chasing, *n*=4 | 0.22 / 0.21 / 0.21 | 0.23 / 0.23 / 0.23 |
| associative recall, *n*=8 | 0.28 / 0.28 / 0.27 | 0.29 / 0.28 / 0.30 |

**No.** 4× more steps moved nothing. Validation loss plateaus at the same value for all
three models, including the 8-layer one, so the bottleneck is not depth or loops.

Likely causes, **untested**: the single-token supervision signal, or the task
encodings. Phase 2 needs a diagnosis (denser supervision, curriculum over hops/keys,
learning-rate sweep) before these tasks can compare architectures.

---

## 7. Quantization accuracy (`results/phase1_main/quantization.csv`)

All 56 phase1_main checkpoints were evaluated at their ID *n*. Accuracy below is the seed
mean.

| | fp32 | bf16 (autocast) | int8 dynamic | int8 weights (fake) | **int4 weights (fake)** |
|---|---|---|---|---|---|
| addition loop_1x8 | 0.992 | 0.992 | 0.994 | 0.992 | 0.991 |
| addition std_L8 | 0.996 | 0.995 | 0.996 | 0.996 | 0.991 |
| reverse loop_1x8 | 0.477 | 0.478 | 0.475 | 0.474 | 0.472 |
| reverse std_L8 | 0.962 | 0.961 | 0.965 | 0.963 | 0.957 |
| addition std_L1 | 0.655 | 0.653 | 0.646 | 0.656 | 0.586 |

**Quantization error does not visibly compound over 8 loops at this scale.** The looped
model loses no more than the deep one, even with 4-bit per-channel weights.

The largest drop is for the weakest model (`std_L1`, −7 points at INT4).

INT4 is accuracy-only (fake quantization); no INT4 kernel was timed.

---

## 8. CPU inference speed (`results/cpu_inference/b1c37d2713`, idle machine, median of 15)

Pair: `std_L8` vs `loop_1x8` (same FLOPs), vocab 256, RoPE.

* **Weight sharing gave no fp32 latency advantage**: the loop/std ratio ranged 0.96–1.06
  for d 64–1024 and sequence length 64–512.
  * **Caveat:** this CPU has a 504 MB L3, so even `std_L8` at d=1024 (386 MB fp32 weights)
    fits in cache.
  * The cache-reuse benefit that sharing could give needs a machine with a small L3, or
    larger models. It is untested here.
* **Thread scaling, 1→4 threads, is poor at batch 1**: 1.5× at d=128, 2.2–2.4× at d=512.
  It is better at batch 8 (2.3–3.1×).
* **INT8 dynamic quantization**: 1.4–2.9× faster than fp32, similar for both
  architectures.
* **BF16 autocast**: 1.2–4.8× faster. At d=1024, batch 1, BF16 helped the looped model
  far more (3.6×) than the deep one (1.16×). A follow-up check
  (`benchmarks/bf16_cast_check.py`, `results/bf16_cast_check/output.txt`, 1 thread, d=1024, *L*=128, batch 1) found the
  cause:

  | 2 runs | fp32 | bf16 autocast | bf16 weights pre-cast |
  |---|---|---|---|
  | std_L8 | 222 / 222 ms | 198 / 179 ms | 56 / 65 ms |
  | loop_1x8 | 193 / 201 ms | 56 / 59 ms | 48 / 49 ms |

  Autocast converts each distinct weight matrix on every forward call. The looped model
  has one set of weights, so the conversion is cheap. **With weights stored in BF16, the
  gap mostly disappears.** Deployments should store BF16 weights rather than rely on
  autocast.
* **Profile** (`results/profile/`, 4 threads, d=256, *L*=128, batch 8): matmuls (`addmm`)
  take 51–52% of self-CPU time. The rest is GELU (11–12%), flash attention (9–11%), and
  `copy_`, `mul`, `add`, `cat` and `neg` (together about 20%, mostly from the RoPE and
  head reshapes). The breakdown is the same for both architectures. A fused RoPE /
  attention-prep kernel is the most obvious non-GEMM optimisation target.

Plots: `plots/scale.png`, `plots/threads.png`, `plots/precision.png`.

---

## Summary: where looped Transformers win and lose (Phase 1, CPU, ≤1.6 M params)

| | Looped wins | Looped loses or ties |
|---|---|---|
| **Parameters** | Same accuracy as 8 distinct layers on addition with 8× fewer parameters | |
| **Compute and time** | | Same FLOPs and wall-clock as the deep model; at equal wall-clock a cheaper model trains more steps and does as well |
| **Reliability** | | Higher seed variance (reverse, UT); fixed-depth models break at any other loop count |
| **Generalisation** | With a loop-step embedding: 2×-length addition up to 98% (5/6 seeds partial), where deep models score 0 | Without the embedding, no better than deep models |
| **Adaptive compute** | Random-depth training + confidence halting: 2.4× fewer loops at equal accuracy | Halting fails for fixed-depth models; the hidden state never converges |
| **Memory** | Per-loop checkpointing −60% memory at +24% time | Sharing alone saves no training memory (activations dominate) |
| **Deployment** | Weights 8× smaller; INT4 costs ≤1 point | No fp32 latency gain on this large-L3 CPU |

## Limitations

* Single machine and CPU model; 1–6 seeds.
* Models ≤ 1.6 M parameters trained (inference timed up to d=1024).
* Training latencies were measured under 4-job contention; latency claims use the
  idle-machine benchmark only.
* Algorithmic tasks only. Language modelling, JEPA and MoE are not started.
* 4 of 7 tasks unlearned by every model, so they cannot discriminate architectures yet.
