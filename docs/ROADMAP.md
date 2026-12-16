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
## Phase 9 — Looped causal language models

Details and measured results: [docs/phase9_lm.md](phase9_lm.md).

| Item | Status |
|---|---|
| TinyStories data prep (byte-level BPE 4096, uint16 tokens) | ✅ `scripts/prepare_tinystories.py` |
| Same-params / same-FLOPs comparison, 2 seeds, 41M tokens | ✅ looped −0.031 loss vs same params, +0.066 vs same FLOPs (`scripts/train_lm.py`) |
| Test-time loop count; deep supervision (linear weights) | ✅ deep supervision usable at every T but 0.013 worse at T=4 and 2× training time |
| Longer training, larger models, WikiText-2, Japanese | ⬜ |
| Looped MoE with 8 / 16 experts, same FLOPs | ✅ beats `std_L6`: −0.006 / −0.024 mean loss (more params: 7.1M / 11.3M vs 5.8M) |
| Looped MoE (top-1, 4 experts) vs per-loop MLPs, same FLOPs | ✅ both cut the gap to `std_L6` from +0.066 to ~+0.02; MoE also robust to the test-time loop count |
| Control: standard 6-block model with a MoE in every block | ✅ gains −0.015 only; looped E16 is 0.010 better at ~12M params but not reliably (4/6 seeds, p = 0.18), standard MoE beats looped E8 at ~8M (−0.010) |
| Looped MoE (8 / 16 experts) + cheap deep supervision | ✅ E16 at T=2: 1.682 vs `std_L6` 1.689 and 14 % faster at batch 1 on CPU; costs +0.009 at T=4 and +33 % training time |
| Cheaper deep supervision (one extra loop loss) | ✅ final + loop 2 matches every-loop supervision for T=2–6 at 62 % of the training time |
| Per-token adaptive depth at generation time (KV cache) | ✅ no gain: hand-set rules match or trail a fixed T and are slower at batch 1 (`scripts/lm_adaptive_eval.py`) |

## Phase 7 — Full-duplex streaming (spoken-dialogue direction)

Motivation and design: [docs/phase7_duplex.md](phase7_duplex.md). Built in stages, so
each stage can be measured on CPU before audio is involved.

| Step | Item | Status |
|---|---|---|
| 7.1 | KV-cache incremental inference (standard + looped, chunked prefill), shared with LM work | ✅ `models/cache.py`, `model.step()`, tested == full forward |
| 7.2 | Per-frame adaptive loops under a hard per-frame budget, KV sharing for skipped loops | ✅ `halting.adaptive_step` (unit-tested) |
| 7.3 | Toy 2-channel duplex task: turn end, response, barge-in, backchannel; free-running streaming metrics | ✅ `duplex/`, `scripts/duplex_eval.py` |
| 7.4 | Measured comparison std vs looped (accuracy, turn-taking, loops per frame type, per-frame latency vs 80 ms) | ✅ results in phase7_duplex.md |
| 7.4b | Share K/V across loops to shrink the looped KV cache | ✅ zero-shot fails; trained-in `kv_source: input` 1/loops memory, no accuracy loss (phase7_duplex.md §5) |
| 7.5 | Real speech tokens: pre-tokenize audio with an existing neural codec (offline), 2-stream model à la dGSLM / Moshi | 🟡 single-stream done: Mimi tokens of LibriSpeech 100 h, depth/temporal comparison incl. 12000-step confirmation ([§7](phase7_duplex.md#7-real-codec-tokens-mimi-tokens-of-librispeech-roadmap-75-first-part)); 2-stream on pseudo-dialogues mixed from LibriSpeech ([§7D](phase7_duplex.md#7d-two-streams-pseudo-dialogues-from-librispeech-roadmap-75-second-part)), with a turn-end cue control ([§7E](phase7_duplex.md#7e-does-a-prosodic-turn-end-cue-make-listening-pay-off)); real conversational 2-channel data needs a licensed corpus |
| 7.6 | Looped depth decoder for the codebooks within a frame (loop index = codebook level) | ✅ synthetic RVQ, incl. KV-cached baselines ([§6](phase7_duplex.md#6-depth-decoder-for-multi-codebook-frames-roadmap-76)) |
| 7.7 | Japanese duplex dialogue data (cf. J-Moshi) and evaluation (turn-taking timing, backchannel, latency) | ⬜ |

## Phase 8 — Looped Vision Transformer

Details and measured results: [docs/phase8_vit.md](phase8_vit.md); conclusions in its "What this says" section and the README headline table.

| Item | Status |
|---|---|
| ViT ends (patch embedding, mean-pool classifier) on the standard / looped cores | ✅ `vision/` |
| CIFAR-10 on CPU: same-FLOPs / same-params comparison, 2 seeds | ✅ looped 75.5 % vs 74.5 % (2× params) / 74.2 % (same params), 20 epochs |
| Test-time loop count, random-depth training | ✅ fixed-T model only good near T; random-T flat but −2.7 points |
| Per-image early exit (confidence) incl. real batch-1 CPU timing | ✅ needs random-T or deep-supervision training; with deep supervision slightly ahead of a 3-block ViT on accuracy per block; no measured wall-clock gain at batch 1 (random-T model) |
| Closing the fixed-T / anytime gap: deep supervision (equal / linear weights / random T), random-then-fixed, mixed T | ✅ linearly weighted deep supervision: −0.3 points at T=4 vs fixed-T, 75.1 % at T=2 |
| Paired batch-1 timing of early exit vs fixed T | ✅ per-loop decoding makes exit slower than a small fixed T at equal accuracy |
| 60-epoch check (1 seed) | ✅ fixed-T lead over same-FLOPs ViT vanishes (+0.04); linearly weighted deep supervision best (81.9 % vs 80.9 %) |
| 60 epochs, 3 seeds, 4 variants | ✅ loop_T4 ties same-FLOPs std_L6 (80.93 vs 81.01), +0.75 over same-params std_L3 (80.19); loop_sup_lin best on every seed (81.60, +0.59 over std_L6) |
| Width d=192, 60 epochs, 2 seeds (`std_L6` vs `loop_sup_lin`) | ✅ lead shrinks from +0.81 to +0.16 (81.74 vs 81.58, one seed reversed); d=128 loop_sup_lin (0.61M) ≈ d=192 std_L6 (2.69M) |
| Learned halting head (frozen models, trained on val) | ✅ no gain over softmax for loop_sup_lin (−0.01…−0.15); +3…+6 points for loop_T4 but still far below loop_sup_lin |
| Longer training, wider than 192, jointly trained halting, per-token depth, ImageNet scale | ⬜ |
