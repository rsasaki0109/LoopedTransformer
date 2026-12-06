#!/usr/bin/env python
"""Per-frame depth-decoding latency at a larger, Mimi-like size (random weights).

    python benchmarks/depth_latency.py > results/phase7_depth/<machine>/depth_latency.txt
Q=8 codebooks of 1024 codes, d_model 512, batch 1, greedy, median of 100 frames.
"""
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from looped_transformer.models.depth_decoder import FrameLM

VARIANTS = {"parallel": dict(depth="parallel"), "std_d2": dict(depth="std", depth_layers=2),
            "std_d4": dict(depth="std", depth_layers=4), "loop_1x4": dict(depth="loop", depth_loops=4),
            "recur": dict(depth="recur")}
torch.set_num_interop_threads(1)
print("Q=8, K=1024, d=512, batch 1, greedy; median ms per frame (depth decoder only)")
for th in (1, 4):
    torch.set_num_threads(th)
    for name, kw in VARIANTS.items():
        torch.manual_seed(0)
        m = FrameLM(levels=8, codes=1024, d_model=512, n_heads=8, temporal_layers=1, **kw).eval()
        z = torch.randn(1, 512)
        with FlopCounterMode(display=False) as fc:
            m.sample_frame(z, 0.0)
        for _ in range(10):
            m.sample_frame(z, 0.0)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            m.sample_frame(z, 0.0)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        print(f"threads={th} {name:9s} depth params {m.num_params('depth')/1e6:6.2f} M  "
              f"FLOPs/frame {fc.get_total_flops()/1e6:8.1f} M  {ts[50]:7.2f} ms (p90 {ts[90]:7.2f})", flush=True)
