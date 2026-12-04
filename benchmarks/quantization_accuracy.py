#!/usr/bin/env python
"""Accuracy (and INT8 speed) of post-training quantization on trained checkpoints.

    python benchmarks/quantization_accuracy.py results/phase1_main --threads 1

For every run directory containing checkpoint.pt + result.json: evaluate fp32,
bf16 autocast, dynamic INT8 (real kernels), and weight-only fake-quant INT8/INT4
on the in-distribution evaluation set, and time batch-1 latency where kernels exist.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from looped_transformer.data import get_task
from looped_transformer.inference import time_forward
from looped_transformer.models import ModelConfig, build_model
from looped_transformer.quantization import dynamic_int8, fake_quantize_weights, quantized_size_bytes
from looped_transformer.training.evaluate import eval_batches, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--filter", default="")
    ap.add_argument("--samples", type=int, default=512)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rows = []
    for ck in sorted(Path(args.root).rglob("checkpoint.pt")):
        d = ck.parent
        if args.filter not in d.name or not (d / "result.json").exists():
            continue
        res = json.loads((d / "result.json").read_text())
        cfg = res["config"]
        mc = ModelConfig.from_dict(cfg["model"])
        model = build_model(mc)
        model.load_state_dict(torch.load(ck, weights_only=False)["model"])
        model.eval()
        task = get_task(cfg["task"]["name"], cfg["task"].get("positions", "absolute"))
        n = cfg["task"]["train_max_n"]
        bs = eval_batches(task, n, args.samples)
        one = task.generate(1, n, torch.Generator().manual_seed(1))
        variants = {
            "fp32": (model, None, 32),
            "bf16": (model, torch.bfloat16, 16),
            "int8_dynamic": (dynamic_int8(model), None, 8),
            "w8_fake": (fake_quantize_weights(model, 8), None, 8),
            "w4_fake": (fake_quantize_weights(model, 4), None, 4),
        }
        for name, (m, ac, bits) in variants.items():
            ev = evaluate(m, bs, autocast_dtype=ac)
            lat = None
            if not name.endswith("_fake"):
                lat = time_forward(m, one.inputs, reps=20, autocast_dtype=ac,
                                   positions=one.positions)["latency_ms_median"]
            rows.append(dict(run=d.name, variant=name, seq_acc=ev["seq_acc"], token_acc=ev["token_acc"],
                             loss=ev["loss"], latency_ms_bs1=lat, threads=args.threads,
                             weight_bytes=quantized_size_bytes(model, bits) if bits < 32 else
                             quantized_size_bytes(model, 32)))
            print(f"{d.name:40s} {name:13s} acc {ev['seq_acc']:.3f} lat {lat if lat is None else round(lat, 3)}",
                  flush=True)
    out = Path(args.root) / "quantization.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
