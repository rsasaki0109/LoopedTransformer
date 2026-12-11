#!/usr/bin/env python
"""Phase 8 §10: a learned halting head for per-image early exit of a trained looped ViT.

    python scripts/halting_vit.py --data <cifar-10-batches-py> \
        --runs results/phase8_vit_long/<machine>/loop_sup_lin__s0 ... --out <json>

The looped ViT is frozen. After every loop t = 1..T (T = its trained loop count) the
coda + head are run, as in real early exit, and the per-loop pooled feature z_t (final
norm, mean over patches) and logits are recorded for the 5k validation split and the 10k
test split. The model never saw the validation split in training.

A small halting head q_t = sigmoid(MLP(features_t)) is trained on the validation split
to predict whether loop t's prediction is correct. Features ("full"): z_t, softmax
statistics (max prob, top-1 - top-2 margin, entropy), whether the argmax equals the
previous loop's, the cosine change of z_t from z_{t-1}, and a one-hot of t. "stats" is
the same without z_t. 4000 validation images train the head, 1000 pick the epoch.

On the test split, each rule stops an image at the first loop whose score >= tau (else
at loop T). A dense sweep of tau gives an accuracy / mean-loops curve per rule; curves
are compared at fixed mean loop counts by linear interpolation. Rules:

* ``softmax``: max softmax probability (the rule of §§4-9);
* ``head_stats`` / ``head_full``: the learned head;
* ``agree``: stop once the argmax equals the previous loop's (one point, no tau);
* ``oracle``: stop at the first correct loop (an upper bound, not a usable rule).

Also reported: the AUROC of each score for "loop t is correct", per loop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vit import load_cifar10, normalize  # noqa: E402

from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.utils.env import environment_info  # noqa: E402
from looped_transformer.vision import build_vit  # noqa: E402

GRID = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def load(run: Path):
    r = json.loads((run / "result.json").read_text())
    cfg = ModelConfig.from_dict(r["config"])
    m = build_vit(cfg, 32, r["args"]["patch"])
    m.load_state_dict(torch.load(run / "model.pt"))
    return m.eval(), r


@torch.no_grad()
def per_loop(m, x: torch.Tensor, loops: int, bs: int = 500):
    """Pooled features [L, N, d] and logits [L, N, C] after each loop (coda + head)."""
    zs, lgs = [], []
    for i in range(0, len(x), bs):
        xb = normalize(x[i : i + bs])
        e, rope = m.encode(xb)
        h = m.init_state(e)
        kvp = m.core_kv(e, rope)
        zb, lb = [], []
        for t in range(loops):
            h = m.loop_step(h, e, t, rope, kv_pre=kvp)
            hc = h
            for blk in m.coda:
                hc = blk(hc, rope, None, None)
            z = m.norm_f(hc).mean(dim=1)
            zb.append(z)
            lb.append(m.head(z))
        zs.append(torch.stack(zb))
        lgs.append(torch.stack(lb))
    return torch.cat(zs, 1), torch.cat(lgs, 1)


def features(z: torch.Tensor, lg: torch.Tensor, with_z: bool) -> torch.Tensor:
    """[L, N, F] halting features for every loop."""
    L, N, _ = z.shape
    p = lg.softmax(-1)
    top2 = p.topk(2, -1).values
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    am = lg.argmax(-1)
    agree = torch.zeros(L, N)
    agree[1:] = (am[1:] == am[:-1]).float()
    dz = torch.zeros(L, N)
    dz[1:] = 1 - F.cosine_similarity(z[1:], z[:-1], dim=-1)
    onehot = torch.eye(L)[:, None, :].expand(L, N, L)
    cols = [top2[..., :1], top2[..., :1] - top2[..., 1:], ent[..., None], agree[..., None], dz[..., None], onehot]
    if with_z:
        cols.insert(0, z)
    return torch.cat(cols, -1)


class Head(nn.Module):
    def __init__(self, f: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(ftr, ctr, fva, cva, epochs: int, seed: int) -> Head:
    """BCE on (loop, image) pairs; features standardised with train statistics."""
    torch.manual_seed(seed)
    mu, sd = ftr.reshape(-1, ftr.shape[-1]).mean(0), ftr.reshape(-1, ftr.shape[-1]).std(0) + 1e-6
    head = Head(ftr.shape[-1])
    head.mu, head.sd = mu, sd
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    X = ((ftr - mu) / sd).reshape(-1, ftr.shape[-1])
    Y = ctr.reshape(-1).float()
    Xv, Yv = ((fva - mu) / sd).reshape(-1, fva.shape[-1]), cva.reshape(-1).float()
    g = torch.Generator().manual_seed(seed)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(X), generator=g).split(256):
            loss = F.binary_cross_entropy_with_logits(head(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(head(Xv), Yv).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head


@torch.no_grad()
def head_score(head: Head, f: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(head((f - head.mu) / head.sd))


def exit_at(score: torch.Tensor, tau: float) -> torch.Tensor:
    hit = score >= tau
    hit[-1] = True
    return hit.float().argmax(0)


def curve(score: torch.Tensor, cor: torch.Tensor, n_tau: int = 400) -> list[tuple[float, float]]:
    """(mean loops, accuracy) over a dense tau sweep, sorted by mean loops."""
    N = cor.shape[1]
    qs = torch.quantile(score[:-1].reshape(-1), torch.linspace(0, 1, n_tau)).tolist() + [1.01]
    pts = {}
    for tau in qs:
        s = exit_at(score, tau)
        ml = (s + 1).float().mean().item()
        acc = cor[s, torch.arange(N)].float().mean().item()
        pts[round(ml, 5)] = max(acc, pts.get(round(ml, 5), 0.0))
    return sorted(pts.items())


def at(cv: list[tuple[float, float]], ml: float) -> float | None:
    xs, ys = zip(*cv)
    if ml < xs[0] or ml > xs[-1]:
        return None
    return float(np.interp(ml, xs, ys))


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    s, y = score.numpy(), label.numpy().astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    order = s.argsort()
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    npos = y.sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(s) - npos)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    data = load_cifar10(args.data)
    res = {"env": environment_info(), "args": vars(args), "grid": GRID, "runs": {}}
    for run in map(Path, args.runs):
        m, r = load(run)
        L = m.cfg.num_loops
        zv, lv = per_loop(m, data["x_val"], L)
        zt, lt = per_loop(m, data["x_test"], L)
        cv = lv.argmax(-1) == data["y_val"]
        ct = lt.argmax(-1) == data["y_test"]
        N = ct.shape[1]
        out = {"test_acc_by_loops": ct.float().mean(1).tolist(), "curves": {}, "at": {}, "auroc": {}}
        scores = {"softmax": lt.softmax(-1).max(-1).values}
        for name, with_z in [("head_stats", False), ("head_full", True)]:
            fv, ft = features(zv, lv, with_z), features(zt, lt, with_z)
            head = train_head(fv[:, :4000], cv[:, :4000], fv[:, 4000:], cv[:, 4000:], args.epochs, seed=0)
            scores[name] = head_score(head, ft)
            out[f"{name}_params"] = sum(p.numel() for p in head.parameters())
        for name, sc in scores.items():
            cvv = curve(sc, ct)
            out["curves"][name] = cvv
            out["at"][name] = {str(g): at(cvv, g) for g in GRID}
            out["auroc"][name] = [auroc(sc[t], ct[t]) for t in range(L)]
        am = lt.argmax(-1)
        agree = torch.zeros(L, N, dtype=torch.bool)
        agree[1:] = am[1:] == am[:-1]
        s = exit_at(agree.float(), 0.5)
        out["agree"] = {"mean_loops": (s + 1).float().mean().item(), "acc": ct[s, torch.arange(N)].float().mean().item()}
        first = ct.float().argmax(0)
        any_c = ct.any(0)
        out["oracle"] = {"mean_loops": torch.where(any_c, first + 1, torch.ones_like(first)).float().mean().item(),
                         "acc": any_c.float().mean().item()}
        res["runs"][str(run)] = out
        print(run, json.dumps({k: out[k] for k in ("at", "agree", "oracle")}, indent=None))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
