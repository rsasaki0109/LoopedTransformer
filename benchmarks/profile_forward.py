#!/usr/bin/env python
"""Operator-level CPU profile of one forward (and optionally backward) pass.

    python benchmarks/profile_forward.py --arch loop_1x8 --d 256 --seq 128 --batch 8 --threads 4
Writes a table of the top operators by self CPU time to results/profile/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from looped_transformer.models import ModelConfig, build_model

ARCHS = {
    "std_L8": dict(arch="standard", n_layers=8),
    "loop_1x8": dict(arch="looped", n_shared=1, num_loops=8, input_injection="add"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="loop_1x8", choices=list(ARCHS))
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--out", default="results/profile")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = ModelConfig(vocab_size=256, d_model=args.d, n_heads=max(1, args.d // 64), **ARCHS[args.arch])
    model = build_model(cfg)
    x = torch.randint(0, 256, (args.batch, args.seq))

    def step() -> None:
        if args.backward:
            model.train()
            model(x).logits.float().mean().backward()
        else:
            model.eval()
            with torch.no_grad():
                model(x)

    for _ in range(3):
        step()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(5):
            step()
    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)
    print(table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.arch}_d{args.d}_L{args.seq}_b{args.batch}_t{args.threads}{'_bwd' if args.backward else ''}.txt"
    (out / name).write_text(table)


if __name__ == "__main__":
    main()
