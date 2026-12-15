#!/usr/bin/env python
"""Phase 9: looped vs standard causal language models on TinyStories (CPU).

    python scripts/train_lm.py --data <dir from prepare_tinystories.py> --variant loop_T4 --out <dir>
    python scripts/train_lm.py --data <dir> --sweep --variants std_L6 loop_T4 --seeds 0 1 --jobs 4

Data: uint16 token files (byte-level BPE, 4096 entries, stories joined by <|endoftext|>).
Training samples random windows of ``--seq`` + 1 tokens from ``train.bin``. Evaluation uses
``--n_eval`` fixed windows of ``valid.bin`` (the same for every model and seed).

Variants (d=256, 4 heads, RoPE, tied embeddings):

* ``std_L6`` / ``std_L3`` - 6 / 3 distinct blocks;
* ``loop_T4`` - prelude 1 + shared 1 x 4 + coda 1: the FLOPs of ``std_L6``, the block
  parameters of ``std_L3``;
* ``loop_sup_lin`` - as ``loop_T4``, plus a next-token loss after every loop (coda + head),
  loop t weighted by t (deep supervision, the best ViT recipe of Phase 8);
* ``loop_sup_rand`` - cheaper deep supervision: the final loop plus ONE earlier loop t per
  step, drawn with p(t) proportional to t; weights 0.4 / 0.6 (T=4) make it an unbiased
  estimate of the ``loop_sup_lin`` loss with one extra coda + head instead of three;
* ``loop_sup_mid`` - the final loop plus the fixed loop T/2, weights 0.5 / 0.5;
* ``loop_moe_E4`` - as ``loop_T4``, but the shared block's MLP is a top-1 mixture of 4
  expert MLPs (Switch routing per token and per loop, load-balancing loss x0.01): the
  FLOPs of ``loop_T4``, about the parameters of ``std_L6``;
* ``loop_moe_E8`` / ``loop_moe_E16`` - the same with 8 / 16 experts (same FLOPs);
* ``loop_moe_E8_supmid`` / ``loop_moe_E16_supmid`` - the MoE variants plus the cheap deep
  supervision of ``loop_sup_mid`` (final loop + loop T/2, 0.5 / 0.5);
* ``loop_perloop`` - the control: 4 MLPs in the shared block, loop t uses MLP t (routed by
  loop index instead of by token); attention stays shared.
* ``std_L6_moe_E2`` / ``std_L6_moe_E3`` - the control for the looped MoE: ``std_L6`` with a
  top-1 mixture of 2 / 3 experts in every block (same FLOPs as ``std_L6``; 8.9M / 12.1M
  params, i.e. at least the params of ``loop_moe_E8`` / ``loop_moe_E16``).

Reported (valid, last step, no checkpoint selection): loss / perplexity at the trained loop
count and, for looped models, for every loop count 1..``--max_test_loops``; train time;
a few greedy samples from fixed prompts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from looped_transformer.models import build_model
from looped_transformer.models.blocks import pop_aux_losses
from looped_transformer.models.config import ModelConfig
from looped_transformer.utils.env import environment_info, machine_id
from looped_transformer.utils.monitor import ResourceMonitor

VARIANTS = {
    "std_L6": dict(arch="standard", n_layers=6),
    "std_L6_moe_E2": dict(arch="standard", n_layers=6, core_mlp="moe", moe_experts=2),
    "std_L6_moe_E3": dict(arch="standard", n_layers=6, core_mlp="moe", moe_experts=3),
    "std_L3": dict(arch="standard", n_layers=3),
    "loop_T4": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4),
    "loop_sup_lin": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup="linear"),
    "loop_sup_rand": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup="rand1"),
    "loop_sup_mid": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup="mid"),
    "loop_moe_E4": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="moe", moe_experts=4),
    "loop_moe_E8": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="moe", moe_experts=8),
    "loop_moe_E16": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="moe", moe_experts=16),
    "loop_moe_E8_supmid": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="moe", moe_experts=8, deep_sup="mid"),
    "loop_moe_E16_supmid": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="moe", moe_experts=16, deep_sup="mid"),
    "loop_perloop": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, core_mlp="per_loop"),
}
MOE_AUX = 0.01  # weight of the Switch load-balancing loss
TRAIN_KEYS = ("deep_sup",)
PROMPTS = ["Once upon a time, there was a little", "Tom and his mom went to the", "The cat was sad because"]


def load_tokens(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def batch(data: np.ndarray, starts: torch.Tensor, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.from_numpy(np.stack([data[s : s + seq + 1].astype(np.int64) for s in starts.tolist()]))
    return w[:, :-1], w[:, 1:]


def eval_starts(n_tokens: int, n: int, seq: int) -> torch.Tensor:
    """Fixed, evenly spaced validation windows."""
    return torch.linspace(0, n_tokens - seq - 2, n).long()


@torch.no_grad()
def eval_loss(model, data, starts, seq: int, loops: int | None, bs: int = 16) -> list[float]:
    """Mean next-token loss on the fixed windows: [loss at T=1..loops] for a looped model
    (``loops`` given), else [loss]."""
    model.eval()
    tot = None
    for i in range(0, len(starts), bs):
        x, y = batch(data, starts[i : i + bs], seq)
        if loops is not None:
            lgs = model(x, num_loops=loops, return_all=True).all_logits
        else:
            lgs = [model(x).logits]
        ls = torch.stack([F.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction="sum") for lg in lgs])
        tot = ls if tot is None else tot + ls
    return (tot / (len(starts) * seq)).tolist()


def deep_sup_loss(lgs: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    w = [float(t + 1) for t in range(len(lgs))]
    return sum(wt * F.cross_entropy(lg.flatten(0, 1), y.flatten()) for wt, lg in zip(w, lgs)) / sum(w)


def sparse_sup_plan(kind: str, T: int, gen: torch.Generator) -> tuple[list[int], list[float]]:
    """Loops to decode (ascending, the last is T) and their loss weights for the cheaper
    deep-supervision variants. ``rand1``: one loop t < T with p(t) = t / sum(1..T-1),
    weights (1 - T/S, T/S) with S = sum(1..T): an unbiased estimate of the linear loss."""
    if kind == "rand1":
        p = torch.arange(1, T, dtype=torch.float)
        t = int(torch.multinomial(p / p.sum(), 1, generator=gen)) + 1
        wT = T / (T * (T + 1) / 2)
        return [t, T], [1 - wT, wT]
    if kind == "mid":
        return [T // 2, T], [0.5, 0.5]
    raise ValueError(kind)


@torch.no_grad()
def routing_stats(model, data, starts, seq: int) -> dict:
    """Top-1 expert fractions per loop on the given windows, and how often a token keeps
    the expert of the previous loop."""
    from looped_transformer.models.blocks import SparseMoE

    model.eval()
    mods = [m for m in model.modules() if isinstance(m, SparseMoE)]
    if len(mods) > 1:  # standard model: one MoE per layer, report the load of each layer
        x, _ = batch(data, starts, seq)
        model(x)
        E = len(mods[0].experts)
        return {"fraction_by_layer": [torch.bincount(m.last_routes.flatten(), minlength=E).float()
                                      .div(m.last_routes.numel()).tolist() for m in mods]}
    moe = mods[0]
    routes: list[torch.Tensor] = []
    hook = moe.register_forward_hook(lambda m, i, o: routes.append(m.last_routes.clone()))
    x, _ = batch(data, starts, seq)
    model(x)
    hook.remove()
    E = len(moe.experts)
    frac = [torch.bincount(r.flatten(), minlength=E).float().div(r.numel()).tolist() for r in routes]
    same = [(routes[t] == routes[t - 1]).float().mean().item() for t in range(1, len(routes))]
    return {"fraction_by_loop": frac, "same_as_previous_loop": same}


@torch.no_grad()
def greedy(model, tok, prompt: str, n: int, num_loops: int | None = None) -> str:
    model.eval()
    ids = torch.tensor([tok.encode(prompt).ids])
    for _ in range(n):
        kw = {"num_loops": num_loops} if num_loops else {}
        nxt = model(ids[:, -model.cfg.max_seq_len :], **kw).logits[0, -1].argmax()
        if nxt.item() == 0:
            break
        ids = torch.cat([ids, nxt.view(1, 1)], 1)
    return tok.decode(ids[0].tolist())


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    v = dict(VARIANTS[args.variant])
    tk = {k: v.pop(k) for k in TRAIN_KEYS if k in v}
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    cfg = ModelConfig(vocab_size=meta["vocab"], d_model=args.d_model, n_heads=args.heads, causal=True,
                      pos_encoding="rope", tie_embeddings=True, max_seq_len=args.seq, **v)
    model = build_model(cfg)
    tr, va = load_tokens(Path(args.data) / "train.bin"), load_tokens(Path(args.data) / "valid.bin")
    ev = eval_starts(len(va), args.n_eval, args.seq)
    ev_small = ev[:: max(1, len(ev) // 64)]
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=25, final_div_factor=10)
    g = torch.Generator().manual_seed(args.seed * 7919 + 3)
    gl = torch.Generator().manual_seed(args.seed * 104729 + 11)  # loop sampling; keeps `g` batches identical
    log, start, prior_s, resumed = [], 1, 0.0, 0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        g.set_state(st["g"])
        if "gl" in st:
            gl.set_state(st["gl"])
        log, start, prior_s, resumed = st["log"], st["step"] + 1, st["time_s"], st["resumed"] + 1
        print(f"resumed at step {start}", flush=True)
    T = cfg.num_loops if model.is_looped else None
    with ResourceMonitor() as mon:
        t0 = time.time()
        for step in range(start, args.steps + 1):
            model.train()
            x, y = batch(tr, torch.randint(len(tr) - args.seq - 2, (args.batch,), generator=g), args.seq)
            if tk.get("deep_sup") == "linear":
                loss = deep_sup_loss(model(x, return_all=True).all_logits, y)
            elif tk.get("deep_sup"):
                loops, ws = sparse_sup_plan(tk["deep_sup"], T, gl)
                o = model(x, decode_loops=loops[:-1])
                lgs = o.all_logits + [o.logits]
                loss = sum(w * F.cross_entropy(lg.flatten(0, 1), y.flatten()) for w, lg in zip(ws, lgs))
            else:
                loss = F.cross_entropy(model(x).logits.flatten(0, 1), y.flatten())
            aux = pop_aux_losses(model)
            if aux is not None:
                loss = loss + MOE_AUX * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                vl = eval_loss(model, va, ev_small, args.seq, T)[-1]
                log.append({"step": step, "train_loss": loss.item(), "val_loss": vl,
                            "time_s": prior_s + time.time() - t0})
                print(json.dumps(log[-1]), flush=True)
            if args.checkpoint and (step % args.ckpt_every == 0 or step % args.eval_every == 0):
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "g": g.get_state(), "gl": gl.get_state(), "log": log, "step": step,
                            "time_s": prior_s + time.time() - t0, "resumed": resumed}, ckpt.with_suffix(".tmp"))
                ckpt.with_suffix(".tmp").replace(ckpt)
        train_s = prior_s + time.time() - t0
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(args.data) / "tokenizer.json"))
    res = {"name": out.name, "variant": args.variant, "args": vars(args), "config": cfg.to_dict(),
           "env": environment_info(), "data_meta": meta, "params_total": model.num_params(),
           "effective_depth": cfg.effective_depth, "train_time_s": train_s, "resumed": resumed,
           "tokens_seen": args.steps * args.batch * args.seq, "peak_rss_mb": mon.result.peak_rss_mb, "log": log}
    if model.is_looped:
        L = max(args.max_test_loops, cfg.num_loops)
        ls = eval_loss(model, va, ev, args.seq, L)
        res["val_loss"] = ls[cfg.num_loops - 1]
        res["val_loss_by_loops"] = {t + 1: x for t, x in enumerate(ls)}
        res["samples"] = {f"T{t}": [greedy(model, tok, p, 40, t) for p in PROMPTS] for t in (1, 2, cfg.num_loops)}
    else:
        res["val_loss"] = eval_loss(model, va, ev, args.seq, None)[0]
        res["samples"] = {"T": [greedy(model, tok, p, 40) for p in PROMPTS]}
    res["val_ppl"] = math.exp(res["val_loss"])
    if cfg.core_mlp == "moe":
        res["moe_routing"] = routing_stats(model, va, ev_small, args.seq)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "args", "log", "config", "data_meta")},
                     indent=1))


def sweep(args) -> None:
    root = Path(args.root) / os.environ.get("LT_MACHINE_ID", machine_id())
    jobs = []
    for seed in args.seeds:
        for name in args.variants or VARIANTS:
            o = root / f"{name}__s{seed}"
            if (o / "result.json").exists():
                print(f"skip {o}")
                continue
            jobs.append([sys.executable, __file__, "--data", args.data, "--variant", name, "--seed", str(seed),
                         "--steps", str(args.steps), "--batch", str(args.batch), "--seq", str(args.seq),
                         "--lr", str(args.lr), "--wd", str(args.wd), "--d_model", str(args.d_model),
                         "--heads", str(args.heads), "--n_eval", str(args.n_eval),
                         "--eval_every", str(args.eval_every), "--max_test_loops", str(args.max_test_loops),
                         "--out", str(o), *(["--checkpoint"] if args.checkpoint else [])])
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running: list[subprocess.Popen] = []
    for cmd in jobs:
        while len(running) >= args.jobs:
            running = [p for p in running if p.poll() is None]
            time.sleep(1)
        o = Path(cmd[cmd.index("--out") + 1])
        o.parent.mkdir(parents=True, exist_ok=True)
        running.append(subprocess.Popen(cmd, stdout=open(o.with_suffix(".log"), "a"), stderr=subprocess.STDOUT,
                                        env=env))
    for p in running:
        p.wait()
    print(f"-> {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--variant", default="loop_T4", choices=list(VARIANTS))
    ap.add_argument("--root", default="results/phase9_lm")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--max_test_loops", type=int, default=8)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--out", default="results/phase9_lm/single")
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
