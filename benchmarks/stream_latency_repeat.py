#!/usr/bin/env python
"""Repeated, interleaved per-frame latency (robust to run-to-run drift on shared VMs).

    python benchmarks/stream_latency_repeat.py > results/stream_latency/<machine>/repeat.txt
Each round builds every arch fresh, prefills 750 frames, times 40 one-frame steps; archs are
interleaved within a round. Reports the median over rounds of the per-round medians, and
the range.
"""
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from stream_latency import ARCHS, time_frames  # noqa: E402

from looped_transformer.models import ModelConfig, build_model  # noqa: E402

ROUNDS, CTX = 5, 750
# extra variant: kv_source=input with the K/V projection repeated at every loop (old path)
VARIANTS = {**ARCHS, "loop_1x8_kvin_perloop": ARCHS["loop_1x8_kvin"]}
torch.set_num_interop_threads(1)
print("(loop_1x8_kvin projects the core K/V once per frame; _perloop = once per loop)")
print(f"one stream, {CTX} cached frames, 40 frames/round, {ROUNDS} interleaved rounds; ms/frame")
for th, d, prec in [(1, 1024, "fp32"), (1, 1024, "bf16"), (4, 1024, "fp32"), (1, 512, "fp32")]:
    torch.set_num_threads(th)
    res = {a: [] for a in VARIANTS}
    for r in range(ROUNDS):
        for arch in VARIANTS:
            torch.manual_seed(0)
            m = build_model(ModelConfig(vocab_size=90, d_model=d, n_heads=d // 64, causal=True,
                                        max_seq_len=CTX + 64, **VARIANTS[arch])).eval()
            if arch.endswith("_perloop"):
                m.precompute_kv = False
            if prec == "bf16":
                m = m.to(torch.bfloat16)
            cache = m.new_cache(1)
            with torch.no_grad():
                m.step(torch.randint(0, 90, (1, CTX)), cache)
            time_frames(m, cache, 3, 90)
            res[arch].append(statistics.median(time_frames(m, cache, 40, 90)))
    line = " | ".join(f"{a} {statistics.median(v):6.2f} [{min(v):6.2f}-{max(v):6.2f}]" for a, v in res.items())
    print(f"threads={th} d={d} {prec}: {line}", flush=True)
