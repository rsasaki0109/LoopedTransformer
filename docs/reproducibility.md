# Reproducibility and multi-machine (multi-cloud) experiments

## What is recorded for every run

`results/<sweep>/<machine_id>/<task>__<model>__s<seed>/`

| File | Content |
|---|---|
| `config.yaml` | the fully resolved experiment config (re-runnable with `scripts/train.py --config`) |
| `result.json` | all metrics + `env` block + per-length / per-loop / adaptive evaluations |
| `train_log.csv` | training curve (step, wall time, train/val loss, val accuracy, lr, loops, cumulative train FLOPs) |
| `stdout.log` | console output |
| `checkpoint.pt` | model + optimizer + RNG state (git-ignored; enables resume and post-hoc quantization) |

The `env` block contains CPU model, logical CPU count, SIMD/AMX flags, cache sizes, RAM,
torch thread count, Python/PyTorch/NumPy versions, oneDNN/MKL availability, the ATen CPU
capability (e.g. `AVX512`), and an anonymised `machine_id` (hash of hostname + CPU model;
override with `LT_MACHINE_ID`).

## Determinism

* `seed` seeds Python, NumPy and torch; the training data stream uses its own
  `torch.Generator` seeded from `seed`, so data order does not depend on model init.
* Evaluation sets are generated from a fixed seed per difficulty `n` and are therefore
  **identical across models, seeds and machines**.
* Resume restores model, optimizer, data generator and RNG state; `tests/test_training.py`
  checks that "3 steps + resume to 6" equals "6 steps".
* Bitwise equality across *different* CPUs is not expected (different SIMD kernels);
  compare across machines using seed means.

## Measurement caveats (read before comparing timings)

* Sweeps run several single-thread jobs in parallel (one per core). Latencies recorded
  *inside training runs* are therefore measured under memory-bandwidth contention from
  neighbouring jobs; use `benchmarks/cpu_inference.py` on an idle machine for latency claims.
* `peak_rss_train_mb` includes the PyTorch runtime (~300+ MB). Use
  `peak_rss_train_mb - rss_before_model_mb` for memory attributable to model + training.
* FLOPs: `flops_per_forward_measured` comes from `torch.utils.flop_counter`
  (matmuls and attention only); `train_flops_estimate` is analytic (fwd + 2×bwd of the
  part with a graph, + recomputation when checkpointing).
* Energy and cache-miss counters need RAPL / `perf`, which are typically not exposed in
  cloud VMs/containers; they were unavailable on the machine used for the Phase 1 report
  and are therefore **not reported**.

## Running a sweep on several machines

```bash
# machine A                                     # machine B
python scripts/run_sweep.py SWEEP.yaml \        python scripts/run_sweep.py SWEEP.yaml \
    --jobs 4 --shard 0/2                            --jobs 4 --shard 1/2
```

Each machine writes under its own `machine_id` directory, so result trees can simply be
copied together (`rsync -a results/ central:results/`). Then:

```bash
python scripts/aggregate.py results/<sweep>      # runs.csv, summary.csv, summary.md, plots/
```

To *replicate* (rather than split) a sweep on different hardware, run it unsharded on each
machine; `runs.csv` keeps the `machine` and `cpu_model` columns so results can be grouped
by hardware. Sweeps are resumable: completed runs (existing `result.json`) are skipped.
