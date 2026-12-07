#!/usr/bin/env python
"""Phase 7.5a: FrameLM on real codec tokens (Mimi tokens of LibriSpeech dev-clean).

    python scripts/train_codec.py --tokens <tokens.pt> --depth std --layers 1 --out <dir>
    python scripts/train_codec.py --tokens <tokens.pt> --sweep --jobs 4

Two data modes:
* ``--tokens`` only (first run, "devclean_only"): split by speaker, every 5th speaker
  (sorted ids) held out as the test set; no validation set, last checkpoint reported.
* ``--train_tokens T --tokens E``: train on all of T (e.g. train-clean-100); the speakers of
  E (dev-clean, disjoint from T) are split alternately into validation and test. The
  checkpoint with the best validation NLL (evaluated every ``eval_every`` steps) is
  reported on the test set; the last checkpoint is reported too.

Training: random crops of ``frames`` frames from training utterances.
Evaluation: all non-overlapping ``frames``-frame windows of held-out utterances
(teacher forced in time and level). Metrics: NLL bits/frame (sum over the Q codes),
per-level NLL bits and argmax accuracy.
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

from looped_transformer.models.depth_decoder import FrameLM
from looped_transformer.utils.env import environment_info, machine_id
from looped_transformer.utils.monitor import ResourceMonitor

# name -> (depth kwargs, temporal kwargs)
VARIANTS = {
    "parallel": dict(depth="parallel"),
    "std_d1": dict(depth="std", layers=1),
    "std_d2": dict(depth="std", layers=2),
    "loop_d1x2": dict(depth="loop", loops=2),
    "recur": dict(depth="recur"),
    "t_std_L1": dict(depth="std", layers=1, tlayers=1),
    "t_loop_1x4": dict(depth="std", layers=1, tlayers=1, tloops=4),
}


def split(tok: dict, q: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    spks = sorted(set(tok["speaker"].values()))
    held = set(spks[::5])
    tr, te = [], []
    for u, c in sorted(tok["codes"].items()):
        (te if tok["speaker"][u] in held else tr).append(c[:, :q].long())
    return tr, te


def val_test(tok: dict, q: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    spks = sorted(set(tok["speaker"].values()))
    val = set(spks[::2])
    va, te = [], []
    for u, c in sorted(tok["codes"].items()):
        (va if tok["speaker"][u] in val else te).append(c[:, :q].long())
    return va, te


def windows(utts: list[torch.Tensor], frames: int) -> torch.Tensor:
    return torch.stack([u[i : i + frames] for u in utts for i in range(0, len(u) - frames + 1, frames)])


def crops(utts: list[torch.Tensor], n: int, frames: int, g: torch.Generator) -> torch.Tensor:
    out = []
    for i in torch.randint(len(utts), (n,), generator=g).tolist():
        u = utts[i]
        s = int(torch.randint(len(u) - frames + 1, (1,), generator=g))
        out.append(u[s : s + frames])
    return torch.stack(out)


@torch.no_grad()
def evaluate(model: FrameLM, data: torch.Tensor, bs: int = 64) -> dict:
    model.eval()
    nll, acc = [], []
    for i in range(0, len(data), bs):
        c = data[i : i + bs]
        lg = model(c)
        nll.append(F.cross_entropy(lg.reshape(-1, model.K), c.reshape(-1), reduction="none").reshape(c.shape))
        acc.append((lg.argmax(-1) == c).float())
    nll, acc = torch.cat(nll) / torch.log(torch.tensor(2.0)), torch.cat(acc)
    return {"nll_bits_per_frame": float(nll.sum(-1).mean()),
            "level_nll_bits": [float(x) for x in nll.mean((0, 1))],
            "level_acc": [float(x) for x in acc.mean((0, 1))], "eval_windows": len(data)}


def run(args) -> None:
    out = Path(args.out)
    if (out / "result.json").exists():
        print(f"skip {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok = torch.load(args.tokens)
    if args.train_tokens:
        ttok = torch.load(args.train_tokens)
        tr = [c[:, : args.q].long() for _, c in sorted(ttok["codes"].items())]
        va, te = val_test(tok, args.q)
        val = windows(va, args.frames)
        meta = {"train": ttok["meta"], "eval": tok["meta"]}
        del ttok
    else:
        tr, te = split(tok, args.q)
        val, meta = None, tok["meta"]
    tr = [u for u in tr if len(u) >= args.frames]
    test = windows(te, args.frames)
    K = tok["meta"]["codebook_size"]
    best = (float("inf"), 0, None)
    model = FrameLM(levels=args.q, codes=K, d_model=args.d_model, n_heads=args.heads,
                    temporal_layers=args.tlayers, depth=args.depth, depth_layers=args.layers,
                    depth_loops=args.loops, temporal_loops=args.tloops)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator().manual_seed(args.seed * 9973 + 5)
    log, start, prior_s, resumed = [], 1, 0.0, 0
    ckpt = out / "checkpoint.pt"  # resume after an interrupted run (deleted when done)
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        g.set_state(st["g"])
        log, best, start, prior_s, resumed = st["log"], st["best"], st["step"] + 1, st["time_s"], st["resumed"] + 1
        print(f"resumed at step {start}", flush=True)
    with ResourceMonitor() as mon:
        t0 = time.time()
        for step in range(start, args.steps + 1):
            model.train()
            c = crops(tr, args.batch, args.frames, g)
            loss = F.cross_entropy(model(c).reshape(-1, K), c.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate(model, val if val is not None else test)
                key = "val_nll_bits" if val is not None else "eval_nll_bits"
                log.append({"step": step, "train_loss": loss.item(), key: ev["nll_bits_per_frame"]})
                print(json.dumps(log[-1]), flush=True)
                if val is not None and ev["nll_bits_per_frame"] < best[0]:
                    best = (ev["nll_bits_per_frame"], step,
                            {k: v.detach().clone() for k, v in model.state_dict().items()})
                if args.checkpoint:
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "g": g.get_state(), "log": log, "best": best,
                                "step": step, "time_s": prior_s + time.time() - t0, "resumed": resumed},
                               ckpt.with_suffix(".tmp"))
                    ckpt.with_suffix(".tmp").replace(ckpt)
    extra = {}
    if val is not None:
        extra = {"last": evaluate(model, test), "best_step": best[1], "best_val_nll_bits": best[0]}
        model.load_state_dict(best[2])
    res = {"name": out.name, "args": vars(args), "env": environment_info(), "tokens_meta": meta,
           "eval_windows_val": 0 if val is None else len(val), **extra,
           "train_utts": len(tr), "params_total": model.num_params(), "params_depth": model.num_params("depth"),
           "params_temporal": model.num_params("temporal"),
           "train_time_s": prior_s + mon.result.wall_s, "resumed": resumed, "peak_rss_mb": mon.result.peak_rss_mb, "log": log,
           **evaluate(model, test)}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "args", "log", "tokens_meta")}, indent=1))


def sweep(args) -> None:
    root = Path(args.root) / os.environ.get("LT_MACHINE_ID", machine_id())
    jobs = []
    for seed in args.seeds:
        for name in args.variants or VARIANTS:
            v = VARIANTS[name]
            extra = ["--train_tokens", args.train_tokens] if args.train_tokens else []
            jobs.append([sys.executable, __file__, "--tokens", args.tokens, *extra, "--seed", str(seed),
                         "--steps", str(args.steps), "--out", str(root / f"{name}__s{seed}"),
                         "--depth", v["depth"], "--layers", str(v.get("layers", 1)),
                         "--loops", str(v.get("loops", 2)), "--tlayers", str(v.get("tlayers", 4)),
                         "--tloops", str(v.get("tloops", 1)), "--d_model", str(args.d_model),
                         "--eval_every", str(args.eval_every), *(["--checkpoint"] if args.checkpoint else [])])
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running: list[subprocess.Popen] = []
    for cmd in jobs:
        while len(running) >= args.jobs:
            running = [p for p in running if p.poll() is None]
            time.sleep(1)
        o = Path(cmd[cmd.index("--out") + 1])
        o.parent.mkdir(parents=True, exist_ok=True)
        running.append(subprocess.Popen(cmd, stdout=open(o.with_suffix(".log"), "w"), stderr=subprocess.STDOUT, env=env))
    for p in running:
        p.wait()
    print(f"-> {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--train_tokens", default="")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--checkpoint", action="store_true", help="save a resumable checkpoint at every eval")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--root", default="results/phase7_codec")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--depth", default="std")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--tlayers", type=int, default=4)
    ap.add_argument("--tloops", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sweep(args) if args.sweep else run(args)


if __name__ == "__main__":
    main()
