#!/usr/bin/env python
"""Phase 8: looped Vision Transformer on CIFAR-10, CPU-first.

    python scripts/train_vit.py --data <cifar-10-batches-py> --sweep --checkpoint

Variants (d=128, 4 heads, 4x4 patches = 64 tokens, mean-pool classifier):
* ``std_L6``     - 6 distinct blocks (the same-FLOPs reference);
* ``std_L3``     - 3 distinct blocks (the same-parameters reference);
* ``loop_T4``    - prelude 1 + shared 1 x 4 loops + coda 1: 6 block applications, 3 blocks
                   of parameters;
* ``loop_rand``  - the same model trained with a random loop count T ~ U{1..7} per batch
                   (mean 4, so the same mean training FLOPs), so that it can be run with
                   any T at test time and stop early per image.
* ``loop_sup``   - T=4, loss averaged over the classifier outputs after every loop
                   (deep supervision; each loop's output goes through the coda and head).
* ``loop_rand_ft`` - random T as ``loop_rand`` for the first 80 % of steps, then T=4.
* ``loop_mix``   - per batch T=4 with probability 0.5, otherwise T ~ U{1..7}.
* ``loop_sup_lin`` - as ``loop_sup``, but loop t's loss weighted by t (later loops count more).
* ``loop_sup_rand`` - deep supervision over all loops of a random T ~ U{1..7}.

Data: the 50k training images are split 45k train / 5k validation (fixed permutation);
the 10k test images are only used for the reported numbers. Augmentation: random crop
(4-pixel zero padding) and horizontal flip.

Reported (test, last step; no checkpoint selection):
* accuracy at the trained loop count;
* looped models: accuracy for every loop count 1..``--max_test_loops``;
* looped models: per-image early exit - stop at the first loop whose softmax confidence
  is >= tau - accuracy and mean loops for several tau.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from looped_transformer.models.config import ModelConfig
from looped_transformer.utils.env import environment_info, machine_id
from looped_transformer.utils.monitor import ResourceMonitor
from looped_transformer.vision import build_vit

VARIANTS = {
    "std_L6": dict(arch="standard", n_layers=6),
    "std_L3": dict(arch="standard", n_layers=3),
    "loop_T4": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4),
    "loop_rand": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, rand_loops=(1, 7)),
    # closing the gap between loop_T4 (best at T=4) and loop_rand (usable at any T):
    "loop_sup": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup=True),
    "loop_rand_ft": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, rand_loops=(1, 7),
                         rand_until=0.8),
    "loop_mix": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, rand_loops=(1, 7),
                     p_fixed=0.5),
    # deep supervision, refined:
    "loop_sup_lin": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup="linear"),
    "loop_sup_rand": dict(arch="looped", n_prelude=1, n_shared=1, n_coda=1, num_loops=4, deep_sup=True,
                          rand_loops=(1, 7)),
}
TRAIN_KEYS = ("rand_loops", "rand_until", "p_fixed", "deep_sup")
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def load_cifar10(root: str | Path) -> dict[str, torch.Tensor]:
    """uint8 images [N, 3, 32, 32] and long labels from the python-pickle release."""
    root = Path(root)

    def read(names):
        xs, ys = [], []
        for n in names:
            with open(root / n, "rb") as f:
                d = pickle.load(f, encoding="bytes")
            xs.append(torch.from_numpy(d[b"data"]).view(-1, 3, 32, 32))
            ys.append(torch.tensor(d[b"labels"]))
        return torch.cat(xs), torch.cat(ys)

    x, y = read([f"data_batch_{i}" for i in range(1, 6)])
    xt, yt = read(["test_batch"])
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    tr, va = perm[:45000], perm[45000:]
    return {"x_train": x[tr], "y_train": y[tr], "x_val": x[va], "y_val": y[va], "x_test": xt, "y_test": yt}


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x.float() / 255.0 - MEAN) / STD


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random crop with 4-pixel zero padding + horizontal flip, on a uint8 batch."""
    b = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (b,), generator=g)
    dy = torch.randint(0, 9, (b,), generator=g)
    flip = torch.rand(b, generator=g) < 0.5
    out = torch.empty_like(x)
    for i in range(b):
        img = xp[i, :, dy[i] : dy[i] + 32, dx[i] : dx[i] + 32]
        out[i] = img.flip(-1) if flip[i] else img
    return out


@torch.no_grad()
def per_loop_logits(model, x: torch.Tensor, y: torch.Tensor, loops: int, bs: int = 500):
    """Correctness [L, N] and confidence [L, N] after each of ``loops`` iterations (looped),
    or [1, N] for a standard model."""
    model.eval()
    cor, conf = [], []
    for i in range(0, len(x), bs):
        xb = normalize(x[i : i + bs])
        if model.is_looped:
            lg = torch.stack(model(xb, num_loops=loops, return_all=True).all_logits)
        else:
            lg = model(xb).logits[None]
        p = lg.softmax(-1)
        conf.append(p.max(-1).values)
        cor.append(lg.argmax(-1) == y[i : i + bs])
    return torch.cat(cor, 1), torch.cat(conf, 1)


def early_exit(cor: torch.Tensor, conf: torch.Tensor, tau: float) -> dict[str, float]:
    """Stop each image at the first loop with confidence >= tau (else the last loop)."""
    L, N = cor.shape
    hit = conf >= tau
    hit[-1] = True
    stop = hit.float().argmax(0)  # first True
    acc = cor[stop, torch.arange(N)].float().mean().item()
    return {"tau": tau, "acc": acc, "mean_loops": (stop + 1).float().mean().item()}


def deep_sup_loss(lgs: list[torch.Tensor], y: torch.Tensor, mode, label_smoothing: float) -> torch.Tensor:
    """Weighted mean of the per-loop losses: equal weights, or weight t for loop t ("linear")."""
    w = [float(t + 1) if mode == "linear" else 1.0 for t in range(len(lgs))]
    return sum(wt * F.cross_entropy(lg, y, label_smoothing=label_smoothing) for wt, lg in zip(w, lgs)) / sum(w)


def train_loops(tk: dict, step: int, steps: int, fixed: int, g: torch.Generator) -> int | None:
    """Loop count for one training batch (None = the model's default)."""
    rand = tk.get("rand_loops")
    if rand is None:
        return None
    if "rand_until" in tk and step > tk["rand_until"] * steps:
        return fixed
    if "p_fixed" in tk and float(torch.rand(1, generator=g)) < tk["p_fixed"]:
        return fixed
    return int(torch.randint(rand[0], rand[1] + 1, (1,), generator=g))


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    v = dict(VARIANTS[args.variant])
    tk = {k: v.pop(k) for k in TRAIN_KEYS if k in v}
    cfg = ModelConfig(vocab_size=10, d_model=args.d_model, n_heads=args.heads, **v)
    model = build_vit(cfg, image_size=32, patch=args.patch)
    data = load_cifar10(args.data)
    xtr, ytr = data["x_train"], data["y_train"]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05,
                                                anneal_strategy="cos")
    g = torch.Generator().manual_seed(args.seed * 7919 + 3)
    log, start, prior_s, resumed = [], 1, 0.0, 0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        g.set_state(st["g"])
        log, start, prior_s, resumed = st["log"], st["step"] + 1, st["time_s"], st["resumed"] + 1
        print(f"resumed at step {start}", flush=True)
    with ResourceMonitor() as mon:
        t0 = time.time()
        for step in range(start, args.steps + 1):
            model.train()
            i = torch.randint(len(xtr), (args.batch,), generator=g)
            xb = normalize(augment(xtr[i], g))
            kw = {}
            T = train_loops(tk, step, args.steps, cfg.num_loops, g)
            if T is not None:
                kw["num_loops"] = T
            if tk.get("deep_sup"):
                lgs = model(xb, return_all=True, **kw).all_logits
                loss = deep_sup_loss(lgs, ytr[i], tk["deep_sup"], args.label_smoothing)
            else:
                loss = F.cross_entropy(model(xb, **kw).logits, ytr[i], label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                cor, _ = per_loop_logits(model, data["x_val"], data["y_val"], cfg.num_loops)
                log.append({"step": step, "train_loss": loss.item(), "val_acc": cor[-1].float().mean().item(),
                            "time_s": prior_s + time.time() - t0})
                print(json.dumps(log[-1]), flush=True)
            if args.checkpoint and (step % args.ckpt_every == 0 or step % args.eval_every == 0):
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "g": g.get_state(), "log": log, "step": step,
                            "time_s": prior_s + time.time() - t0, "resumed": resumed}, ckpt.with_suffix(".tmp"))
                ckpt.with_suffix(".tmp").replace(ckpt)
        train_s = prior_s + time.time() - t0
    L = max(args.max_test_loops, cfg.num_loops) if model.is_looped else 1
    cor, conf = per_loop_logits(model, data["x_test"], data["y_test"], L)
    res = {"name": out.name, "variant": args.variant, "args": vars(args), "config": cfg.to_dict(),
           "env": environment_info(), "params_total": model.num_params(),
           "effective_depth": cfg.effective_depth, "train_time_s": train_s, "resumed": resumed,
           "peak_rss_mb": mon.result.peak_rss_mb, "log": log}
    if model.is_looped:
        T = cfg.num_loops
        res["test_acc"] = cor[T - 1].float().mean().item()
        res["test_acc_by_loops"] = {t + 1: cor[t].float().mean().item() for t in range(L)}
        res["early_exit"] = {f"max{m}": [early_exit(cor[:m], conf[:m], tau) for tau in TAUS]
                             for m in sorted({T, L})}
    else:
        res["test_acc"] = cor[0].float().mean().item()
    (out / "result.json").write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "args", "log", "config")}, indent=1))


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
                         "--steps", str(args.steps), "--batch", str(args.batch), "--d_model", str(args.d_model),
                         "--heads", str(args.heads),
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
    ap.add_argument("--data", required=True, help="cifar-10-batches-py directory")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--variant", default="loop_T4", choices=list(VARIANTS))
    ap.add_argument("--root", default="results/phase8_vit")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--max_test_loops", type=int, default=12)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
