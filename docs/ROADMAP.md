# Roadmap and status

Legend: ✅ implemented + tested + used in a measured experiment · 🧪 implemented + unit-tested, not yet studied systematically · ⬜ not started

## Phase 1 — Minimum viable implementation  ✅

| Item | Status | Where |
|---|---|---|
| Standard Transformer (baseline) | ✅ | `models/standard.py` |
| Looped Transformer (prelude / shared core / coda) | ✅ | `models/looped.py` |
| Universal Transformer (no ACT) | ✅ | `arch: universal` |
| Configurable n_shared, loops, d_model, heads | ✅ | `models/config.py` |
| Loop embedding (none / learned / sinusoidal) | ✅ sinusoidal (6-seed ablation), 🧪 learned | `loop_embedding` |
| Input injection (none / add / concat-adapter) | ✅ add, 🧪 concat | `input_injection` |
| Residual scaling (none / fixed 1/√T / learned LayerScale) | 🧪 | `residual_scale` |
| RoPE / learned / sinusoidal / NoPE, segment ("Abacus") positions | ✅ | `blocks.py`, `data/algorithmic.py` |
| CPU-only training, evaluation, benchmarking | ✅ | `training/`, `benchmarks/` |
| Metrics: params, size, peak RSS, train time, losses, acc, ppl, FLOPs (measured + analytic), tokens/s, latency, CPU util, effective depth, actual loops | ✅ | `training/trainer.py` |
| Seeds, environment fingerprint, JSON/CSV, plots, checkpoint resume, sharded multi-machine sweeps | ✅ | `scripts/run_sweep.py`, `scripts/aggregate.py` |

## Phase 2 — Scientific evaluation (algorithmic reasoning)

Open issue from Phase 1: pointer chasing, associative recall, parity and graph reachability
are not learned by any model even with 4× budget (report §6). Diagnose before using them
to compare architectures.


| Item | Status |
|---|---|
| Copy, Reverse, Addition, Parity, Pointer chasing, Associative recall, Graph reachability | ✅ |
| Maze solving | ⬜ |
| Length / difficulty generalisation evaluation | ✅ |
| Same-params / same-FLOPs comparisons | ✅ (phase1_main) |
| Same wall-clock comparison | ✅ (time-budget LR schedule, see report) |
| Same memory budget | ✅ peak RSS for every run; memory sweep (checkpointing / truncated BPTT) in report §5 |
| Parameter scale 1M/5M/10M/50M | ⬜ training (only ≤1.6M trained so far); inference timing up to ~100M ✅ |
| Seq length 64–512 | inference ✅, training ⬜ |
| Thread scaling 1/2/4 | inference ✅ (8/16 need a larger machine) |

## Phase 3 — Adaptive computation & memory-efficient training

| Item | Status |
|---|---|
| Halting: fixed, hidden-state convergence, output (KL) convergence, confidence, max budget | ✅ `halting/adaptive.py` (per-sample, really skips compute); measured in report §2 |
| Learned halting (ACT / PonderNet) | ⬜ |
| Truncated BPTT, gradient checkpointing, random loop depth (uniform) | ✅ measured (report §2, §5) |
| Random depth log-normal Poisson, curriculum, intermediate supervision | 🧪 `TrainConfig` |
| Knowledge distillation, frozen encoder + trainable predictor | ⬜ |
| BF16 training (autocast) | 🧪 `train.dtype: bf16` |

## Phase 4 — CPU optimisation

| Item | Status |
|---|---|
| Profiling / bottleneck analysis | ✅ `benchmarks/profile_forward.py` (report §8); next target: fused RoPE / attention prep |
| INT8 dynamic quantization: speed + accuracy | ✅ `quantization/`, `benchmarks/` |
| INT4: accuracy via weight fake-quant | ✅ ; INT4 *speed* ⬜ (needs a real kernel, e.g. torchao / llama.cpp-style) |
| BF16 / AMX inference | ✅ measured (autocast vs pre-cast weights) |
| Weight-sharing cache-reuse measurement | ✅ no effect on a 504 MB-L3 CPU; needs a small-cache machine |
| ONNX Runtime, C++ backend, fused ops, NEON | ⬜ |

## Phase 5 — Looped JEPA ⬜  (Moving MNIST, 2D grid world, action-conditioned latent prediction)
## Phase 6 — Looped MoE ⬜
## Language modelling (TinyStories, WikiText-2, Japanese) ⬜ — model supports `causal: true` already.
