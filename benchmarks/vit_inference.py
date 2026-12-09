#!/usr/bin/env python
"""Phase 8: CPU inference of the trained ViTs (CIFAR-10, 32x32, 64 patch tokens).

    python benchmarks/vit_inference.py --runs results/phase8_vit/<machine> --data <cifar-10-batches-py>

1. Batch-1 latency and batch-256 throughput of every variant (looped models at several
   loop counts), interleaved over ``--rounds`` rounds; median and min-max over rounds.
2. Real per-image early exit at batch 1: run the core loop by loop, decode after every
   loop (coda + head), stop when softmax confidence >= tau. Reports test accuracy, mean
   loops and measured mean latency per image on ``--n_exit`` test images, against the
   same model at a fixed loop count.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_vit import load_cifar10, normalize  # noqa: E402

from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.utils.env import environment_info  # noqa: E402
from looped_transformer.vision import build_vit  # noqa: E402


def load(run: Path):
    r = json.loads((run / "result.json").read_text())
    cfg = ModelConfig.from_dict(r["config"])
    m = build_vit(cfg, 32, r["args"]["patch"])
    m.load_state_dict(torch.load(run / "model.pt"))
    return m.eval(), r


@torch.no_grad()
def time_call(fn, reps: int) -> float:
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return st.median(ts)


@torch.no_grad()
def exit_forward(m, x: torch.Tensor, tau: float, max_loops: int) -> tuple[torch.Tensor, int]:
    """Batch-1 early exit: decode after every loop, stop at confidence >= tau."""
    e, rope = m.encode(x)
    h = m.init_state(e)
    kvp = m.core_kv(e, rope)
    for t in range(max_loops):
        h = m.loop_step(h, e, t, rope, kv_pre=kvp)
        lg = m.decode(h, rope)
        if t + 1 == max_loops or lg.softmax(-1).max().item() >= tau:
            return lg, t + 1
    raise AssertionError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--n_exit", type=int, default=1000)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.7, 0.8, 0.9])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    runs = Path(args.runs)
    models = {p.name.split("__")[0]: load(p) for p in sorted(runs.glob(f"*__s{args.seed}"))
              if (p / "result.json").exists()}
    data = load_cifar10(args.data)
    res = {"env": environment_info(), "seed": args.seed, "latency": {}, "early_exit": {}}

    # 1. latency / throughput
    cases = []
    for name, (m, r) in models.items():
        for T in ([1, 2, 4, 6, 8] if m.is_looped else [None]):
            cases.append((name, T))
    x1 = normalize(data["x_test"][:1])
    xb = normalize(data["x_test"][:256])
    for th in args.threads:
        torch.set_num_threads(th)
        lat = {f"{n}@T{T}" if T else n: [] for n, T in cases}
        thr = {k: [] for k in lat}
        for _ in range(args.rounds):
            random.shuffle(cases)
            for n, T in cases:
                m = models[n][0]
                kw = {"num_loops": T} if T else {}
                k = f"{n}@T{T}" if T else n
                lat[k].append(time_call(lambda: m(x1, **kw), args.reps) * 1e3)
                thr[k].append(256 / time_call(lambda: m(xb, **kw), 3))
        res["latency"][th] = {k: {"batch1_ms_median": st.median(v), "batch1_ms_min": min(v), "batch1_ms_max": max(v),
                                  "batch256_img_s_median": st.median(thr[k])} for k, v in lat.items()}
        for k, v in sorted(res["latency"][th].items()):
            print(f"threads={th} {k:16s} b1 {v['batch1_ms_median']:6.2f} ms ({v['batch1_ms_min']:.2f}-"
                  f"{v['batch1_ms_max']:.2f})  b256 {v['batch256_img_s_median']:7.0f} img/s", flush=True)

    # 2. real early exit at batch 1 (1 thread)
    torch.set_num_threads(1)
    xs, ys = data["x_test"][: args.n_exit], data["y_test"][: args.n_exit]
    for name, (m, r) in models.items():
        if not m.is_looped:
            continue
        T = m.cfg.num_loops
        out = {}
        for tau, mx in [(None, T)] + [(t, T) for t in args.taus] + ([(t, 8) for t in args.taus]
                                                                     if name == "loop_rand" else []):
            correct, loops, ts = 0, 0, []
            for i in range(len(xs)):
                xi = normalize(xs[i : i + 1])
                t0 = time.perf_counter()
                if tau is None:
                    lg, used = m(xi, num_loops=T).logits, T
                else:
                    lg, used = exit_forward(m, xi, tau, mx)
                ts.append(time.perf_counter() - t0)
                correct += int(lg.argmax(-1).item() == ys[i].item())
                loops += used
            key = "fixed" if tau is None else f"tau{tau}_max{mx}"
            out[key] = {"acc": correct / len(xs), "mean_loops": loops / len(xs),
                        "mean_ms": 1e3 * sum(ts) / len(ts), "median_ms": 1e3 * st.median(ts)}
            print(f"exit {name:10s} {key:14s} acc {out[key]['acc']:.4f} loops {out[key]['mean_loops']:.2f} "
                  f"mean {out[key]['mean_ms']:.2f} ms", flush=True)
        res["early_exit"][name] = out
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
