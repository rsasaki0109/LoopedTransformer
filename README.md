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

## Install

```bash
pip install -e ".[dev]"      # torch (CPU build is fine), numpy, pyyaml, psutil; + pytest, matplotlib, pandas
pytest -q                    # 129 tests, a few seconds on CPU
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
  jepa/          (Phase 5, placeholder)
configs/         base, tasks/, sweeps/
scripts/         train, run_sweep, aggregate, plot_inference
benchmarks/      cpu_inference, quantization_accuracy, profile_forward
results/         measured results (JSON/CSV/plots; checkpoints are git-ignored)
docs/            report, roadmap, related work, reproducibility
```

## Not done yet (see ROADMAP)

* Language modelling (TinyStories / WikiText-2 / Japanese)
* Looped JEPA world models
* Looped MoE
* Learned halting (ACT / PonderNet)
* Training at 5–50M parameters
* A C++ / ONNX backend
* Energy and cache-miss counters, which were not available on the measurement machine
