#!/usr/bin/env python
"""Train + evaluate one FrameLM (temporal Transformer + depth decoder) on synthetic RVQ frames.

    python scripts/train_rvq.py --depth loop --loops 4 --seed 0 --out results/phase7_depth/<name>
    python scripts/train_rvq.py --sweep --jobs 4         # the Phase 7.6 sweep (resumable)

Metrics (fixed evaluation set, true past frames):
* nll_bits_per_frame - teacher-forced joint NLL of all Q codes of a frame (bits)
* level_acc          - per-level argmax accuracy (teacher forced within the frame)
* mse_sample / mse_greedy - latent MSE of a frame generated level by level (T=1 / greedy)
* mse_oracle         - quantisation error of the true codes (lower bound)
* depth FLOPs per frame, depth parameters, per-frame depth decode latency (batch 1)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from looped_transformer.duplex.rvq import RVQData, RVQSpec
from looped_transformer.models.depth_decoder import FrameLM
from looped_transformer.utils.env import environment_info, machine_id
from looped_transformer.utils.monitor import ResourceMonitor

VARIANTS = {
    "parallel": dict(depth="parallel"),
    "std_d1": dict(depth="std", layers=1),
    "std_d2": dict(depth="std", layers=2),
    "std_d4": dict(depth="std", layers=4),
    "loop_1x2": dict(depth="loop", loops=2),
    "loop_1x4": dict(depth="loop", loops=4),
    "recur": dict(depth="recur"),
}
EVAL_SEED = 777


def build(args) -> FrameLM:
    return FrameLM(levels=args.levels, codes=args.codes, d_model=args.d_model, n_heads=args.heads,
                   temporal_layers=args.temporal_layers, depth=args.depth,
                   depth_layers=args.layers, depth_loops=args.loops)


@torch.no_grad()
def evaluate(model: FrameLM, data: RVQData, n_seq: int, frames: int) -> dict:
    model.eval()
    g = torch.Generator().manual_seed(EVAL_SEED)
    x, codes = data.batch(n_seq, frames, g)
    logits = model(codes)  # [B, T, Q, K]
    nll = F.cross_entropy(logits.reshape(-1, model.K), codes.reshape(-1), reduction="none")
    nll = nll.reshape(*codes.shape).sum(-1)  # nats per frame
    acc = (logits.argmax(-1) == codes).float().mean((0, 1))
    z = model.context(codes).reshape(-1, model.heads.shape[1])
    gs = torch.Generator().manual_seed(EVAL_SEED + 1)
    samp = model.sample_frame(z, 1.0, gs).reshape(codes.shape)
    greedy = model.sample_frame(z, 0.0).reshape(codes.shape)
    mse = lambda c: float(((data.decode(c) - x) ** 2).mean())  # noqa: E731
    return {
        "nll_bits_per_frame": float(nll.mean() / torch.log(torch.tensor(2.0))),
        "level_acc": [float(a) for a in acc],
        "mse_sample": mse(samp),
        "mse_greedy": mse(greedy),
        "mse_oracle": mse(codes),
        "latent_var": float(x.var()),
    }


@torch.no_grad()
def depth_cost(model: FrameLM, reps: int = 200) -> dict:
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    z = torch.randn(1, model.heads.shape[1])
    with FlopCounterMode(display=False) as fc:
        model.sample_frame(z, 0.0)
    for _ in range(20):
        model.sample_frame(z, 0.0)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model.sample_frame(z, 0.0)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"depth_flops_per_frame": int(fc.get_total_flops()), "depth_decode_ms_median": ts[len(ts) // 2]}


def run(args) -> None:
    out = Path(args.out)
    if (out / "result.json").exists():
        print(f"skip {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = RVQData(RVQSpec(levels=args.levels, codes=args.codes))
    model = build(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator().manual_seed(args.seed * 9973 + 5)
    log = []
    with ResourceMonitor() as mon:
        model.train()
        for step in range(1, args.steps + 1):
            _, codes = data.batch(args.batch, args.frames, g)
            loss = F.cross_entropy(model(codes).reshape(-1, model.K), codes.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 250 == 0 or step == args.steps:
                log.append({"step": step, "train_loss": loss.item()})
                print(f"step {step} loss {loss.item():.4f}", flush=True)
                model.train()
    res = {
        "name": out.name, "args": vars(args), "env": environment_info(),
        "params_total": model.num_params(), "params_depth": model.num_params("depth"),
        "train_time_s": mon.result.wall_s, "peak_rss_mb": mon.result.peak_rss_mb, "log": log,
        **evaluate(model, data, args.eval_seqs, args.frames), **depth_cost(model),
    }
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "args", "log")}, indent=1))


def sweep(args) -> None:
    root = Path(args.root) / os.environ.get("LT_MACHINE_ID", machine_id())
    jobs = []
    for name, v in VARIANTS.items():
        for seed in args.seeds:
            cmd = [sys.executable, __file__, "--seed", str(seed), "--steps", str(args.steps),
                   "--out", str(root / f"{name}__s{seed}"), "--depth", v["depth"],
                   "--layers", str(v.get("layers", 2)), "--loops", str(v.get("loops", 2))]
            jobs.append(cmd)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running: list[subprocess.Popen] = []
    for cmd in jobs:
        while len(running) >= args.jobs:
            running = [p for p in running if p.poll() is None]
            time.sleep(1)
        Path(cmd[cmd.index("--out") + 1]).parent.mkdir(parents=True, exist_ok=True)
        log = open(Path(cmd[cmd.index("--out") + 1]).with_suffix(".log"), "w")
        running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    for p in running:
        p.wait()
    print(f"-> {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--root", default="results/phase7_depth")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--depth", default="std")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--codes", type=int, default=16)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--temporal_layers", type=int, default=2)
    ap.add_argument("--eval_seqs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sweep(args) if args.sweep else run(args)


if __name__ == "__main__":
    main()
