#!/usr/bin/env python
"""Per-frame streaming latency and KV-cache size: std_L8 vs loop_1x8 (same FLOPs).

    python benchmarks/stream_latency.py [--out results/stream_latency]

One stream (batch 1), causal, KV cache. Each configuration is timed at two context
lengths: after 0 frames (frames 1..N) and after a chunked prefill of ``--context`` frames
(~1 min of 12.5 Hz frames by default). Weights are random (latency only). bf16 means
weights stored in bf16 (not autocast; see docs/phase1_report.md section 8).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time
from pathlib import Path

import torch

from looped_transformer.models import ModelConfig, build_model
from looped_transformer.utils.env import environment_info, machine_id

ARCHS = {
    "std_L8": dict(arch="standard", n_layers=8),
    "loop_1x8": dict(arch="looped", n_shared=1, num_loops=8, input_injection="add"),
    "loop_1x8_kvin": dict(arch="looped", n_shared=1, num_loops=8, input_injection="add",
                          kv_source="input"),
}
FRAME_MS = 80.0


@torch.no_grad()
def time_frames(model, cache, n_frames: int, vocab: int) -> list[float]:
    out = []
    for _ in range(n_frames):
        x = torch.randint(0, vocab, (1, 1))
        t0 = time.perf_counter()
        model.step(x, cache)
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/stream_latency")
    ap.add_argument("--dims", default="256,512,1024")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--context", type=int, default=750)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--archs", default="std_L8,loop_1x8")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = Path(args.out) / os.environ.get("LT_MACHINE_ID", machine_id())
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_interop_threads(1)
    vocab = 90
    rows = []
    for d, arch, th, prec in itertools.product(map(int, args.dims.split(",")), args.archs.split(","),
                                               map(int, args.threads.split(",")), ["fp32", "bf16"]):
        torch.set_num_threads(th)
        torch.manual_seed(0)
        cfg = ModelConfig(vocab_size=vocab, d_model=d, n_heads=max(1, d // 64), causal=True,
                          max_seq_len=args.context + args.frames + 8, **ARCHS[arch])
        model = build_model(cfg).eval()
        if prec == "bf16":
            model = model.to(torch.bfloat16)
        for ctx in (0, args.context):
            cache = model.new_cache(1)
            if ctx:
                with torch.no_grad():
                    model.step(torch.randint(0, vocab, (1, ctx)), cache)  # chunked prefill
            time_frames(model, cache, 3, vocab)  # warm-up
            ts = sorted(time_frames(model, cache, args.frames, vocab))
            row = dict(arch=arch, d_model=d, threads=th, precision=prec, context=ctx,
                       params=model.num_params(),
                       kv_cache_mb=cache.nbytes() * cache.length / cache.max_len / 2**20,
                       frame_ms_median=ts[len(ts) // 2], frame_ms_p90=ts[int(0.9 * len(ts))],
                       frame_ms_max=ts[-1], fits_80ms=ts[-1] < FRAME_MS)
            rows.append(row)
            print(f"{arch:9s} d={d:4d} th={th} {prec} ctx={ctx:4d} "
                  f"{row['frame_ms_median']:7.2f} ms (p90 {row['frame_ms_p90']:7.2f})  "
                  f"KV {row['kv_cache_mb']:7.1f} MB used", flush=True)
    with open(out / f"stream_latency{args.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "env.json").write_text(json.dumps(environment_info(), indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
