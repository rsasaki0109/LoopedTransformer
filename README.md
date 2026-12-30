# LoopedTransformer — CPU-first recurrent-depth AI

A small, reproducible research platform for **looped (weight-shared, recurrent-depth)
Transformers** that runs entirely on CPU. CUDA is optional and never required.

The question is not "do looped Transformers win?" but **where they win and where they lose
on a CPU-sized budget** (minutes of training, ≤ a few M parameters). Every comparison
reports cost (parameters, FLOPs, wall-clock, peak RAM, latency) next to accuracy. Every
number in the docs comes from a run in `results/`; nothing is reported that was not run.

* Phase 1 report with all measured results: **[docs/phase1_report.md](docs/phase1_report.md)**
* Phase 7, full-duplex streaming (KV-cache decoding, toy 2-channel dialogue, per-frame latency): **[docs/phase7_duplex.md](docs/phase7_duplex.md)**
* Phase 8, looped Vision Transformer on CIFAR-10 (same-FLOPs / same-params, test-time loops, early exit): **[docs/phase8_vit.md](docs/phase8_vit.md)**
* Browser demo (GitHub Pages): the 100M Vision Looped MoE Transformer of alfredplpl, running in JavaScript with per-loop expert routing: **[docs/demo/vision-looped-moe](docs/demo/vision-looped-moe/)**
* Browser demo: this repo's looped MoE language model (TinyStories, 11.3M params), with the loop count T from 1 to 8 and a side-by-side T=1–4 comparison: **[docs/demo/looped-lm](docs/demo/looped-lm/)** (live: https://rsasaki0109.github.io/LoopedTransformer/demo/looped-lm/)
* Browser demo gallery: https://rsasaki0109.github.io/LoopedTransformer/demo/ — start with the zero-setup [name-anything camera](https://rsasaki0109.github.io/LoopedTransformer/demo/clip-now/) (not looped, [docs/demo/clip-now](docs/demo/clip-now/)); also includes a non-looped CLIP few-shot camera with a "none of these" answer ([docs/demo/clip-teach](docs/demo/clip-teach/)), a non-looped CLIP baseline, "name it and the camera finds it" (zero-shot over a candidate list you type, [docs/demo/clip-camera](docs/demo/clip-camera/); measured CIFAR-10 83.6 % / CIFAR-100 60.0 % zero-shot with the 8-bit model on the first 1000 test images), and "teach it anything" (few-shot nearest-class-mean on per-loop features, [docs/demo/looped-vit-teach](docs/demo/looped-vit-teach/); features improve with every loop on unseen classes), and also handwritten digits drawn with a finger or shown on paper (MNIST looped ViT, 98.3 % MNIST test accuracy at 4 loops) and a 30-class sketch guesser (Quick, Draw!, 85.3 % on held-out drawings): **[docs/demo/looped-vit-draw](docs/demo/looped-vit-draw/)**
* Browser demo: real-time phone/PC camera classification with this repo's looped ViT (CIFAR-10, 0.61M params), per-loop predictions and confidence early exit, WebAssembly SIMD: **[docs/demo/looped-vit-camera](docs/demo/looped-vit-camera/)** (live: https://rsasaki0109.github.io/LoopedTransformer/demo/looped-vit-camera/)
* Phase 9, looped causal language models on TinyStories (same-params / same-FLOPs, test-time loops, deep supervision): **[docs/phase9_lm.md](docs/phase9_lm.md)**
* Status per roadmap item: [docs/ROADMAP.md](docs/ROADMAP.md)
* Literature and the design decisions it drove: [docs/related_work.md](docs/related_work.md)
* What is recorded, measurement caveats, multi-machine runs: [docs/reproducibility.md](docs/reproducibility.md)

## Phase 1 headline results (measured; details and caveats in the report)

One 4-core Xeon, ≤1.6 M parameters, minutes of training per run, 1–6 seeds.

| | Measured |
|---|---|
| Same params | 1 layer × 8 loops beats 1 layer: addition 1.00 vs 0.66, reverse 0.48 vs 0.00 |
| Same FLOPs | Ties 8 distinct layers on addition with 8× fewer parameters (0.996 vs 0.997); worse and seed-unstable on reverse (0.48 vs 0.97) |
| Same wall-clock | No advantage: time per step equals the deep model's |
| Length generalisation | A sinusoidal loop-step embedding gives 2×-length addition up to 0.98 (5/6 seeds partial); all models without it score 0 |
| Test-time loops | Fixed-depth models only work at their training depth; random-depth training makes 2–32 loops all work |
| Adaptive halting | Random-depth model + confidence halting: 99.5% with 3.4 loops instead of 8; hidden-state convergence never triggers |
| Memory | Per-loop checkpointing: −60% training memory, +24% time, same result |
| Quantization | INT8 / INT4-weight cost ≤1 point for looped models (errors do not compound over loops) |
| CPU latency | No fp32 latency gain from weight sharing at equal FLOPs on this large-L3 CPU |
| Negative | Parity, pointer chasing, associative recall, graph reachability unlearned by every model, even with 4× steps |

## Phase 8 headline results (measured; details in [docs/phase8_vit.md](docs/phase8_vit.md))

A looped ViT on CIFAR-10, trained on the same 4-core Xeon: d=128 (d=192 in the last
row), 60 epochs, 3 seeds unless noted. "Looped" means prelude + 1 shared block × 4 +
coda: 0.61M parameters, the FLOPs of a 6-block ViT.

| | Measured (test accuracy) |
|---|---|
| Same params | Looped 80.93 % vs 3-block ViT 80.19 % (+0.75 on every seed, close to the +0.82 from doubling the parameters) |
| Same FLOPs | Ties the 6-block ViT, which has 2× the params (80.93 vs 81.01 %); the +1.1 lead at 20 epochs was a short-training effect |
| Deep supervision, later loops weighted more | Best at d=128 on every seed: 81.60 %, +0.59 over the 6-block ViT; at d=192 (2 seeds) only +0.16, within noise |
| One model, several budgets | With that deep supervision: 78.6 / 81.0 / 81.6 % at T=1/2/4; trained at fixed T=4 instead: 41 % at T=1 |
| Per-image early exit | Softmax confidence: 81.5 % at 2.0 loops on average vs 81.0 % at fixed T=2. A learned halting head adds nothing here. Not faster at batch 1 on CPU, because of per-loop decoding |
| CPU speed | Same as the standard ViT with equal FLOPs; the gain is parameters and memory |

## Phase 9 headline results (measured; details in [docs/phase9_lm.md](docs/phase9_lm.md))

TinyStories, BPE with 4096 entries, d=256, context 256, 41M training tokens, 2 seeds,
validation loss (lower is better). "Looped" means prelude + 1 shared block × 4 + coda:
3.42M parameters, the FLOPs of a 6-block model.

| | Measured |
|---|---|
| Same params | Looped 1.755 vs 3-block 1.786 (−0.031, both seeds); doubling the distinct blocks gives −0.097 |
| Same FLOPs | Clearly behind the 6-block model (1.689): +0.066 / +0.067; unlike CIFAR-10, no tie |
| Test-time loops | Trained at fixed T=4: 3.11 at T=1, 1.92 at T=8; only usable near T=4 |
| Deep supervision, later loops weighted more | Usable at every T (1.84 / 1.77 / 1.76 / 1.77 at T=1–4) but 0.013 worse at T=4, and 2× training time (the 4096-way output projection runs after every loop) |
| Looped MoE (idea from alfredplpl/Vision-Looped-MoE-Transfomer) | Shared MLP → top-1 mixture of 4 experts, same FLOPs: gap to the 6-block model drops from +0.066 to +0.017 / +0.026 (1.710); a per-loop-MLP control ties at T=4 but breaks at other loop counts, the MoE does not |
| Looped MoE, more experts | 8 / 16 experts at the same FLOPs beat the 6-block model: 1.682 / 1.665 vs 1.689 (both seeds better; with 7.1M / 11.3M vs 5.8M parameters) |
| Control: the same MoE in a standard 6-block model | Experts help the standard model much less (−0.015 vs −0.07 to −0.09 for the looped one); at ~12M parameters the 16-expert looped model is 0.010 better on average but not reliably (4 of 6 seeds, 1.666 vs 1.676, paired t-test p = 0.18), at ~8M the standard MoE is better (1.673 vs 1.682, 2 seeds); on CPU the standard MoE is 30–35 % slower per token than the dense model, the looped MoE 8–9 % faster than the standard MoE |
| Looped MoE + cheap deep supervision | 16 experts with the final + loop-2 loss: 1.674 at T=4 (+0.009 vs no deep supervision), but 1.682 at T=2 and 1.669 at T=3, still below the 6-block model (both seeds); at T=2 14 % faster per token than the 6-block model on CPU (2.30 vs 2.67 ms) |
| Cheaper deep supervision | A loss on the final loop + loop 2 only: same loss as every-loop supervision for T=2–6 (1.767 at T=4), 6.0 h vs 9.6 h training; T=1 is no longer usable (2.01) |
| Per-token adaptive loops at generation time (KV cache) | No gain: confidence / KL / state-change halting match or trail a fixed T, and at batch 1 on CPU the decoding rules are slower than fixed T=4 (e.g. KL at 2.15 loops: 3.80 vs 2.72 ms per token) |
| CPU decoding speed (batch 1, KV cache, 1 thread) | Looping itself costs no time per token (looped 6-block-FLOPs model 2.60 ms vs 6-block 2.67 ms); the MoE adds 17–28 %. An earlier "+14 % for looping" came from a timing path that copied the KV cache at every loop; fixed and re-measured |

## Install

```bash
pip install -e ".[dev]"      # torch (CPU build is fine), numpy, pyyaml, psutil; + pytest, matplotlib, pandas
pytest -q                    # 145 tests, a few seconds on CPU
```

## Quickstart

```bash
# one experiment (results/…/result.json, train_log.csv, checkpoint.pt)
python scripts/train.py --config configs/tasks/addition.yaml \
    --set model.arch=looped model.n_shared=1 model.num_loops=8 train.steps=500 \
    --out results/quick/addition_loop

# a sweep (resumable; one subprocess per run; --jobs = parallel single-thread runs)
python scripts/run_sweep.py configs/sweeps/phase1_main.yaml --jobs 4
python scripts/aggregate.py results/phase1_main        # runs.csv, summary.md, plots/

# CPU inference benchmark (run on an otherwise idle machine)
python benchmarks/cpu_inference.py --suite all
python scripts/plot_inference.py results/cpu_inference/<machine_id>

# INT8 / INT4 accuracy on trained checkpoints, operator profile
python benchmarks/quantization_accuracy.py results/phase1_main --threads 1
python benchmarks/profile_forward.py --arch loop_1x8 --d 256 --seq 128 --batch 8 --threads 4
```

### Multi-cloud / multi-machine

```bash
python scripts/run_sweep.py SWEEP.yaml --jobs 4 --shard 0/3   # machine A
python scripts/run_sweep.py SWEEP.yaml --jobs 4 --shard 1/3   # machine B …
rsync -a results/ central:results/ && python scripts/aggregate.py results/<sweep>
```

Each machine writes under its own anonymised `machine_id`; `runs.csv` keeps the CPU model
per run so results can be split by hardware.

## Models

All models share one block implementation (pre-norm, RoPE / learned / sinusoidal / no
positions, `F.scaled_dot_product_attention`).

| `arch` | Structure |
|---|---|
| `standard` | `n_layers` distinct blocks |
| `looped` | **prelude** (`n_prelude` blocks) → **shared core** (`n_shared` blocks) × `num_loops` → **coda** (`n_coda` blocks) |
| `universal` | Universal-Transformer-style: shared core only, with a loop-step signal and no input re-injection |

Looped options: `loop_embedding` (none / learned / sinusoidal), `input_injection`
(none / add / concat-adapter), `residual_scale` (none / fixed 1/√T / learned LayerScale),
`max_loops`.

Training options (`train.*`):
* `bptt_loops`: truncated backprop through the last k loops
* `grad_checkpoint`: per-loop activation checkpointing
* `loop_sampling`: random depth, uniform or log-normal-Poisson
* `intermediate_supervision`
* task curriculum
* `dtype: bf16`
* `time_budget_s`: same-wall-clock comparisons

Inference: per-sample adaptive halting (`halting/adaptive.py`). Criteria are
hidden-state convergence, output-KL convergence, confidence, and a maximum-loops budget.
Halted samples leave the batch, so the compute is actually skipped.

## Benchmarks (Phase 1)

Algorithmic tasks use an output-slot format, with targets only on output positions:
copy, reverse, multi-digit addition, parity, pointer chasing, associative recall, and
graph reachability. Each task is trained up to difficulty *n* and evaluated beyond it to
measure length generalisation. Evaluation sets are fixed per *n* and identical across
models, seeds and machines.

## Repository layout

```
src/looped_transformer/
  models/        config, blocks, standard, looped (+ universal)
  halting/       adaptive per-sample halting
  data/          algorithmic task generators
  training/      config (YAML + overrides), trainer (resume, time budget), evaluation
  inference/     latency benchmark helper
  quantization/  dynamic INT8, INT8/INT4 weight fake-quant
  utils/         env fingerprint, RSS/CPU monitor, FLOPs (measured + analytic)
  vision/        ViT ends (patch embedding, pooled classifier) on the same cores (Phase 8)
  duplex/        toy full-duplex task and streaming evaluation (Phase 7)
  jepa/          (Phase 5, placeholder)
configs/         base, tasks/, sweeps/
scripts/         train, run_sweep, aggregate, plot_inference, train_vit, halting_vit, …
benchmarks/      cpu_inference, quantization_accuracy, profile_forward, vit_inference, …
results/         measured results (JSON/CSV/plots; checkpoints are git-ignored)
docs/            report, roadmap, related work, reproducibility
```

## Not done yet (see ROADMAP)

* Language modelling beyond the TinyStories study of Phase 9 (longer training, larger models, Japanese)
* Looped JEPA world models
* Looped MoE
* Learned halting trained jointly with the model (ACT / PonderNet); a post-hoc halting
  head was tried for the ViT (Phase 8 §10)
* Training at 5–50M parameters
* A C++ / ONNX backend
* Energy and cache-miss counters, which were not available on the measurement machine
