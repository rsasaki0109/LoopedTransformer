#!/usr/bin/env python
"""CPU inference benchmark: latency / throughput / achieved GFLOP/s.

Randomly initialised weights (timing does not depend on the values). Compares a
standard 8-layer Transformer with a 1-block x 8-loop Looped Transformer, i.e. the
*same FLOPs* pair, across hidden size, sequence length, threads, batch and precision.

Run on an otherwise idle machine:

    python benchmarks/cpu_inference.py --suite all --out results/cpu_inference
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path

import torch

from looped_transformer.inference import time_forward
from looped_transformer.models import ModelConfig, build_model
from looped_transformer.quantization import dynamic_int8
from looped_transformer.utils import environment_info, measured_forward_flops, set_seed
from looped_transformer.utils.env import machine_id

ARCHS = {
    "std_L8": dict(arch="standard", n_layers=8),
    "loop_1x8": dict(arch="looped", n_shared=1, num_loops=8, input_injection="add"),
}

SUITES = {
    # thread scaling (does weight sharing change parallel efficiency?)
    "threads": dict(d=[128, 512], seq=[128], threads=[1, 2, 4], batch=[1, 8], prec=["fp32"]),
    # size x length scaling, incl. a large model whose unshared weights stress the caches
    "scale": dict(d=[64, 128, 256, 512, 1024], seq=[64, 256, 512], threads=[4], batch=[1], prec=["fp32"]),
    # precision: fp32 vs bf16 autocast vs dynamic int8
    "precision": dict(d=[256, 512, 1024], seq=[128], threads=[1, 4], batch=[1, 8], prec=["fp32", "bf16", "int8"]),
}


def build(arch: str, d: int) -> torch.nn.Module:
    cfg = ModelConfig(vocab_size=256, d_model=d, n_heads=max(1, d // 64), max_seq_len=2048,
                      pos_encoding="rope", **ARCHS[arch])
    return build_model(cfg).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=[*SUITES, "all"])
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", default="results/cpu_inference")
    args = ap.parse_args()
    out = Path(args.out) / os.environ.get("LT_MACHINE_ID", machine_id())
    out.mkdir(parents=True, exist_ok=True)
    suites = list(SUITES) if args.suite == "all" else [args.suite]
    torch.set_num_interop_threads(1)
    rows = []
    for suite in suites:
        s = SUITES[suite]
        for d, arch in itertools.product(s["d"], ARCHS):
            set_seed(0)
            base = build(arch, d)
            n_params = base.num_params()
            for prec in s["prec"]:
                model = dynamic_int8(base) if prec == "int8" else base
                ac = torch.bfloat16 if prec == "bf16" else None
                for seq, th, bs in itertools.product(s["seq"], s["threads"], s["batch"]):
                    torch.set_num_threads(th)
                    idx = torch.randint(0, 256, (bs, seq))
                    flops = measured_forward_flops(base, idx)
                    r = time_forward(model, idx, reps=args.reps, autocast_dtype=ac)
                    row = dict(suite=suite, arch=arch, d_model=d, seq_len=seq, threads=th, batch=bs,
                               precision=prec, params=n_params, weight_mb_fp32=n_params * 4 / 2**20,
                               flops=flops, gflops_per_s=flops / (r["latency_ms_median"] / 1e3) / 1e9,
                               **{k: v for k, v in r.items() if k not in ("seq_len", "batch_size")})
                    rows.append(row)
                    print(f"{suite:9s} {arch:9s} d={d:4d} L={seq:3d} th={th} bs={bs} {prec:4s} "
                          f"{r['latency_ms_median']:8.2f} ms  {row['gflops_per_s']:6.1f} GFLOP/s", flush=True)
    with open(out / "inference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "env.json").write_text(json.dumps(environment_info(), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
