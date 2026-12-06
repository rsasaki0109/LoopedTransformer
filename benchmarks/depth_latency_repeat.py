#!/usr/bin/env python
"""Depth-decoder latency, repeated and interleaved, with and without the intra-frame KV cache.

    python benchmarks/depth_latency_repeat.py > results/phase7_depth/<machine>/depth_latency_cached.txt
Q=8 codebooks of 1024 codes, d_model 512, random weights, batch 1, greedy. Each round
measures every variant (median of 50 frames) in a fresh random order; the table gives the
median and min-max over rounds, plus the ratio to recur within each round.
"""
import argparse
import random
import statistics as st
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from looped_transformer.models.depth_decoder import FrameLM

VARIANTS = {
    "parallel": (dict(depth="parallel"), False),
    "std_d1": (dict(depth="std", depth_layers=1), False),
    "std_d1_kv": (dict(depth="std", depth_layers=1), True),
    "std_d2": (dict(depth="std", depth_layers=2), False),
    "std_d2_kv": (dict(depth="std", depth_layers=2), True),
    "std_d4": (dict(depth="std", depth_layers=4), False),
    "std_d4_kv": (dict(depth="std", depth_layers=4), True),
    "loop_1x4": (dict(depth="loop", depth_loops=4), False),
    "loop_1x4_kv": (dict(depth="loop", depth_loops=4), True),
    "recur": (dict(depth="recur"), False),
}

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--frames", type=int, default=50)
ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
args = ap.parse_args()
torch.set_num_interop_threads(1)
models, flops = {}, {}
for name, (kw, cached) in VARIANTS.items():
    torch.manual_seed(0)
    m = FrameLM(levels=8, codes=1024, d_model=512, n_heads=8, temporal_layers=1, **kw).eval()
    with FlopCounterMode(display=False) as fc:
        m.sample_frame(torch.randn(1, 512), 0.0, cached=cached)
    models[name], flops[name] = (m, cached), fc.get_total_flops()
print(f"Q=8, K=1024, d=512, batch 1, greedy; {args.rounds} interleaved rounds x median of "
      f"{args.frames} frames; ms per frame (depth decoder only)")
rng = random.Random(0)
for th in args.threads:
    torch.set_num_threads(th)
    res = {n: [] for n in VARIANTS}
    for _ in range(args.rounds):
        order = list(VARIANTS)
        rng.shuffle(order)
        for name in order:
            m, cached = models[name]
            z = torch.randn(1, 512)
            for _ in range(5):
                m.sample_frame(z, 0.0, cached=cached)
            ts = []
            for _ in range(args.frames):
                t0 = time.perf_counter()
                m.sample_frame(z, 0.0, cached=cached)
                ts.append((time.perf_counter() - t0) * 1e3)
            res[name].append(st.median(ts))
    print(f"\nthreads={th}")
    print(f"{'variant':12s} {'params M':>8s} {'GFLOPs':>7s} {'median ms':>10s} {'min-max':>15s} {'x recur':>8s}")
    for name in VARIANTS:
        r = res[name]
        ratio = st.median(a / b for a, b in zip(r, res["recur"]))
        print(f"{name:12s} {models[name][0].num_params('depth')/1e6:8.2f} {flops[name]/1e9:7.3f} "
              f"{st.median(r):10.2f} {min(r):7.2f}-{max(r):7.2f} {ratio:8.2f}", flush=True)
