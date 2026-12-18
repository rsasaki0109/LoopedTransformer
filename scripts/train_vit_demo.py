#!/usr/bin/env python
"""Small looped ViTs for the browser demos: grayscale 28x28 datasets padded to 32x32
(MNIST, Quick, Draw!) and colour 32x32 street-view digits (SVHN).

    python scripts/train_vit_demo.py --dataset mnist --data <dir with the 4 MNIST .gz files> --out <dir>
    python scripts/train_vit_demo.py --dataset quickdraw --data <dir with <class>.npy files> --out <dir>
    python scripts/train_vit_demo.py --dataset svhn --data <dir with train_32x32.mat, test_32x32.mat> --out <dir>

Model: the Phase 8 ``loop_sup_lin`` layout (prelude 1 + shared 1 x 4 loops + coda 1, deep
supervision weighted by loop index), 4x4 patches of the 32x32 image (64 tokens); 1 input
channel (MNIST, QuickDraw: white strokes on black, as released) or 3 (SVHN).

Data:
* mnist: the 60k training images split 55k train / 5k validation (fixed permutation);
  the 10k test images only for the reported numbers.
* quickdraw: the first 11,500 drawings of each class file (the simplified 28x28 bitmaps),
  split per class 10,000 train / 500 validation / 1,000 test.
* cifar100: the 50k training images split 45k train / 5k validation (fixed permutation),
  10k test; 100 fine classes. Augmentation adds horizontal flips.
* svhn: the 73,257 "train" images split 68,257 train / 5,000 validation (fixed permutation);
  the 26,032 "test" images only for the reported numbers ("extra" is not used). Label 10
  is digit 0.

Augmentation (both): random shift of up to 3 pixels and random scale 0.8-1.15 with
rotation up to 12 degrees (affine grid), no flip (digits and many drawings are not mirror
symmetric). Reported: test accuracy by loop count and per-image early exit, as in
``train_vit.py``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train_vit
from looped_transformer.models.config import ModelConfig
from looped_transformer.utils.env import environment_info
from looped_transformer.vision import build_vit

QUICKDRAW_CLASSES = ["apple", "banana", "bicycle", "bird", "butterfly", "car", "cat", "clock", "cloud", "cup",
                     "dog", "eye", "fish", "flower", "guitar", "hat", "house", "ice cream", "key", "moon",
                     "pizza", "rabbit", "rainbow", "smiley face", "snake", "star", "sun", "t-shirt", "tree",
                     "umbrella"]


def _pad32(x: np.ndarray) -> torch.Tensor:
    """uint8 [N, 28, 28] -> uint8 [N, 1, 32, 32] with 2 pixels of zero padding."""
    return F.pad(torch.from_numpy(x.copy()).view(-1, 1, 28, 28), (2, 2, 2, 2))


def load_mnist(root: Path) -> dict:
    def imgs(n):
        with gzip.open(root / n) as f:
            return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)

    def labels(n):
        with gzip.open(root / n) as f:
            return torch.from_numpy(np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64))

    x, y = _pad32(imgs("train-images-idx3-ubyte.gz")), labels("train-labels-idx1-ubyte.gz")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    tr, va = perm[:55000], perm[55000:]
    return {"x_train": x[tr], "y_train": y[tr], "x_val": x[va], "y_val": y[va],
            "x_test": _pad32(imgs("t10k-images-idx3-ubyte.gz")), "y_test": labels("t10k-labels-idx1-ubyte.gz"),
            "classes": [str(i) for i in range(10)]}


def load_quickdraw(root: Path, n_train=10000, n_val=500, n_test=1000) -> dict:
    parts = {k: ([], []) for k in ("train", "val", "test")}
    n = n_train + n_val + n_test
    for ci, c in enumerate(QUICKDRAW_CLASSES):
        raw = (root / f"{c.replace(' ', '_')}.npy").read_bytes()  # possibly a truncated download
        assert raw[:6] == b"\x93NUMPY" and raw[6] == 1
        off = 10 + int.from_bytes(raw[8:10], "little")
        x = np.frombuffer(raw, np.uint8, count=n * 784, offset=off).reshape(n, 28, 28)
        for k, (a, b) in {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n)}.items():
            parts[k][0].append(_pad32(x[a:b]))
            parts[k][1].append(torch.full((b - a,), ci, dtype=torch.long))
    out = {}
    for k, (xs, ys) in parts.items():
        out[f"x_{k}"], out[f"y_{k}"] = torch.cat(xs), torch.cat(ys)
    out["classes"] = QUICKDRAW_CLASSES
    return out


def load_svhn(root: Path) -> dict:
    import scipy.io

    def read(n):
        d = scipy.io.loadmat(root / n)
        x = torch.from_numpy(d["X"]).permute(3, 2, 0, 1).contiguous()  # [N, 3, 32, 32]
        y = torch.from_numpy(d["y"].ravel().astype(np.int64)) % 10
        return x, y

    x, y = read("train_32x32.mat")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    tr, va = perm[5000:], perm[:5000]
    xt, yt = read("test_32x32.mat")
    return {"x_train": x[tr], "y_train": y[tr], "x_val": x[va], "y_val": y[va], "x_test": xt, "y_test": yt,
            "classes": [str(i) for i in range(10)]}


def load_cifar100(root: Path) -> dict:
    """The python release (cifar-100-python): 50k train split 45k / 5k validation, 10k test,
    fine labels (100 classes)."""
    import pickle

    def read(n):
        with open(root / n, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        return torch.from_numpy(d["data"]).view(-1, 3, 32, 32), torch.tensor(d["fine_labels"])

    x, y = read("train")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    tr, va = perm[:45000], perm[45000:]
    xt, yt = read("test")
    with open(root / "meta", "rb") as f:
        names = pickle.load(f, encoding="latin1")["fine_label_names"]
    return {"x_train": x[tr], "y_train": y[tr], "x_val": x[va], "y_val": y[va], "x_test": xt, "y_test": yt,
            "classes": names}


LOADERS = {"mnist": load_mnist, "quickdraw": load_quickdraw, "svhn": load_svhn, "cifar100": load_cifar100}
FLIP = {"cifar100"}  # datasets where a mirrored image is still a valid example


def augment(x: torch.Tensor, g: torch.Generator, flip: bool = False) -> torch.Tensor:
    """Random affine (scale 0.8-1.15, rotation +-12 deg, shift +-3 px) on a uint8 batch."""
    b = x.shape[0]
    s = 0.8 + 0.35 * torch.rand(b, generator=g)
    r = (torch.rand(b, generator=g) * 2 - 1) * math.radians(12)
    t = (torch.rand(b, 2, generator=g) * 2 - 1) * (3 / 16)  # 3 px in [-1, 1] coordinates of 32 px
    cos, sin = torch.cos(r) / s, torch.sin(r) / s
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x.float(), grid, align_corners=False).round().clamp(0, 255).to(torch.uint8)
    if flip:
        f = torch.rand(b, generator=g) < 0.5
        out[f] = out[f].flip(-1)
    return out


def make_normalize(mean, std):
    """mean, std: one value per channel."""
    m = torch.tensor(mean).view(1, -1, 1, 1)
    sd = torch.tensor(std).view(1, -1, 1, 1)
    return lambda x: (x.float() / 255.0 - m) / sd


@torch.no_grad()
def per_loop(model, norm, x, y, loops, bs=500):
    model.eval()
    cor, conf = [], []
    for i in range(0, len(x), bs):
        lg = torch.stack(model(norm(x[i : i + bs]), num_loops=loops, return_all=True).all_logits)
        conf.append(lg.softmax(-1).max(-1).values)
        cor.append(lg.argmax(-1) == y[i : i + bs])
    return torch.cat(cor, 1), torch.cat(conf, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--max_test_loops", type=int, default=8)
    ap.add_argument("--ckpt_every", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = LOADERS[args.dataset](Path(args.data))
    xtr, ytr = data["x_train"], data["y_train"]
    channels = xtr.shape[1]
    sample = xtr[:20000].float() / 255
    mean = sample.mean(dim=(0, 2, 3)).tolist()
    std = sample.std(dim=(0, 2, 3)).tolist()
    norm = make_normalize(mean, std)
    v = dict(train_vit.VARIANTS["loop_sup_lin"])
    v.pop("deep_sup")
    cfg = ModelConfig(vocab_size=len(data["classes"]), d_model=args.d_model, n_heads=args.heads, **v)
    model = build_vit(cfg, image_size=32, patch=4, channels=channels)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05,
                                                anneal_strategy="cos")
    g = torch.Generator().manual_seed(args.seed * 7919 + 3)
    log, start, prior_s = [], 1, 0.0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        g.set_state(st["g"])
        log, start, prior_s = st["log"], st["step"] + 1, st["time_s"]
        print(f"resumed at step {start}", flush=True)
    t0 = time.time()
    for step in range(start, args.steps + 1):
        model.train()
        i = torch.randint(len(xtr), (args.batch,), generator=g)
        lgs = model(norm(augment(xtr[i], g, args.dataset in FLIP)), return_all=True).all_logits
        loss = train_vit.deep_sup_loss(lgs, ytr[i], "linear", args.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            cor, _ = per_loop(model, norm, data["x_val"], data["y_val"], cfg.num_loops)
            log.append({"step": step, "train_loss": loss.item(), "val_acc": cor[-1].float().mean().item(),
                        "time_s": prior_s + time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
        if step % args.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "g": g.get_state(), "log": log, "step": step, "time_s": prior_s + time.time() - t0},
                       ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").replace(ckpt)
    L = args.max_test_loops
    cor, conf = per_loop(model, norm, data["x_test"], data["y_test"], L)
    res = {"name": out.name, "dataset": args.dataset, "variant": "loop_sup_lin", "args": vars(args),
           "config": cfg.to_dict(), "classes": data["classes"], "mean": mean, "std": std,
           "n_train": len(xtr), "n_test": len(data["y_test"]), "env": environment_info(),
           "params_total": model.num_params(), "train_time_s": prior_s + time.time() - t0, "log": log,
           "test_acc_by_loops": {t + 1: cor[t].float().mean().item() for t in range(L)},
           "early_exit_max4": [train_vit.early_exit(cor[:4], conf[:4], tau) for tau in train_vit.TAUS]}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    torch.save(model.state_dict(), out / "model.pt")
    ckpt.unlink(missing_ok=True)
    print(json.dumps({k: res[k] for k in ("params_total", "train_time_s", "test_acc_by_loops", "early_exit_max4")},
                     indent=1))


if __name__ == "__main__":
    main()
