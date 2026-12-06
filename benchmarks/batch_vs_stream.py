#!/usr/bin/env python
"""Same machine, same models: whole-sequence forward vs one-frame KV-cache decode.

Separates "weight sharing helps per-frame decoding" from machine differences.
    python benchmarks/batch_vs_stream.py > results/stream_latency/<machine>/batch_vs_stream.txt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from stream_latency import ARCHS, time_frames  # noqa: E402

from looped_transformer.inference.benchmark import time_forward  # noqa: E402
from looped_transformer.models import ModelConfig, build_model  # noqa: E402

torch.set_num_interop_threads(1)
print("median ms; 'forward' = full causal forward of 128 tokens (batch 1); "
      "'frame' = one-token KV-cache step after 128 cached tokens")
for th in (1, 4):
    torch.set_num_threads(th)
    for d in (512, 1024):
        res = {}
        for arch in ARCHS:
            torch.manual_seed(0)
            m = build_model(ModelConfig(vocab_size=90, d_model=d, n_heads=d // 64, causal=True,
                                        max_seq_len=256, **ARCHS[arch])).eval()
            idx = torch.randint(0, 90, (1, 128))
            fwd = time_forward(m, idx, reps=10)["latency_ms_median"]
            cache = m.new_cache(1)
            with torch.no_grad():
                m.step(idx, cache)
            time_frames(m, cache, 3, 90)
            fr = sorted(time_frames(m, cache, 40, 90))[20]
            res[arch] = (fwd, fr)
        s, l = res["std_L8"], res["loop_1x8"]
        print(f"threads={th} d={d}: forward std {s[0]:7.2f} loop {l[0]:7.2f} (loop/std {l[0]/s[0]:.2f}) | "
              f"frame std {s[1]:6.2f} loop {l[1]:6.2f} (loop/std {l[1]/s[1]:.2f})", flush=True)
