#!/usr/bin/env python
"""Is the BF16-autocast speedup gap between std_L8 and loop_1x8 caused by per-call weight casts?

Compares fp32, bf16 autocast (casts fp32 weights each forward), and bf16-stored weights.
    python benchmarks/bf16_cast_check.py > results/bf16_cast_check/output.txt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from cpu_inference import build  # noqa: E402

from looped_transformer.inference.benchmark import time_forward  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
idx = torch.randint(0, 256, (1, 128))
print("d=1024 seq=128 batch=1 threads=1, median of 15 reps [ms]")
for arch in ["std_L8", "loop_1x8"]:
    m = build(arch, 1024)
    fp = time_forward(m, idx, reps=15)["latency_ms_median"]
    ac = time_forward(m, idx, reps=15, autocast_dtype=torch.bfloat16)["latency_ms_median"]
    pre = time_forward(build(arch, 1024).to(torch.bfloat16), idx, reps=15)["latency_ms_median"]
    print(f"{arch:9s} fp32 {fp:7.1f}  bf16-autocast {ac:7.1f}  bf16-weights-precast {pre:7.1f}")
