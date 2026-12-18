#!/usr/bin/env python
"""Few-shot "teach it yourself" accuracy of a looped ViT's features (for the browser demo).

The demo lets a user show K examples of each of N things and then classifies new camera
frames by the nearest class mean (cosine similarity) of the model's pooled feature, i.e.
the vector the classifier head reads (mean over patches of norm_f(coda(state))), taken
after loop t. This script measures that procedure on classes the model was NOT trained
on: N-way K-shot episodes (K support + Q query images per class, classes and images drawn
at random), accuracy averaged over episodes, for loops 1..L.

    python scripts/fewshot_vit_demo.py --model_dataset cifar100 --run results/demo_models/cifar100_loop_sup_lin \
        --target cifar10 --target_data <cifar-10-batches-py> --out results/demo_models/fewshot_cifar100_on_cifar10.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import train_vit  # noqa: E402
import train_vit_demo  # noqa: E402

from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.vision import build_vit  # noqa: E402


def load_model(model_dataset: str, run: Path):
    res = json.loads((run / "result.json").read_text())
    cfg = ModelConfig.from_dict(res["config"])
    if model_dataset == "cifar10":
        model = build_vit(cfg, patch=res["args"]["patch"])
        norm = train_vit.normalize
    else:
        model = build_vit(cfg, patch=4, channels=3)
        norm = train_vit_demo.make_normalize(res["mean"], res["std"])
    model.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    with torch.no_grad():  # the demo runs fp16-rounded weights
        for p in model.parameters():
            p.copy_(p.half().float())
    return model.eval(), norm


@torch.no_grad()
def features(model, norm, x: torch.Tensor, loops: int, bs: int = 500) -> torch.Tensor:
    """Pooled features [loops, N, d]: the head's input after every loop."""
    feats = []
    hook = model.head.register_forward_pre_hook(lambda m, a: feats.append(a[0].detach()))
    out = []
    for i in range(0, len(x), bs):
        feats.clear()
        model(norm(x[i : i + bs]), num_loops=loops, return_all=True)
        # with return_all the head runs once per loop, then once more for the final output
        out.append(torch.stack(feats[:loops]))
    hook.remove()
    return torch.cat(out, 1)


def load_target(name: str, root: str, exclude_classes=()) -> tuple[torch.Tensor, torch.Tensor, list]:
    if name == "cifar10":
        d = train_vit.load_cifar10(root)
        names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    elif name == "svhn":
        d = train_vit_demo.load_svhn(Path(root))
        names = d["classes"]
    else:
        d = train_vit_demo.load_cifar100(Path(root))
        names = d["classes"]
    return d["x_test"], d["y_test"], names


def episodes(feat: torch.Tensor, y: torch.Tensor, n_way: int, k_shot: int, q: int, n_ep: int, g) -> list[float]:
    """Accuracy per loop (list over loops) averaged over n_ep episodes."""
    L = feat.shape[0]
    f = F.normalize(feat, dim=-1)
    classes = y.unique()
    accs = torch.zeros(L)
    for _ in range(n_ep):
        cl = classes[torch.randperm(len(classes), generator=g)[:n_way]]
        sup, qry, qy = [], [], []
        for j, c in enumerate(cl):
            idx = (y == c).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=g)[: k_shot + q]]
            sup.append(idx[:k_shot])
            qry.append(idx[k_shot:])
            qy.append(torch.full((q,), j))
        qry, qy = torch.cat(qry), torch.cat(qy)
        proto = F.normalize(torch.stack([f[:, s].mean(1) for s in sup], 1), dim=-1)  # [L, n_way, d]
        sim = torch.einsum("lqd,lnd->lqn", f[:, qry], proto)
        accs += (sim.argmax(-1) == qy).float().mean(1)
    return (accs / n_ep).tolist()


def early_exit_sweep(feat, y, n_way=5, k_shot=5, q=15, n_ep=300, temps=(5, 10, 20), taus=(0.5, 0.7, 0.8, 0.9, 0.95), seed=7):
    """The demo's early exit: stop at the first loop where softmax(temp * cosine) to the
    class means reaches tau (else the last loop). Accuracy and mean loops per (temp, tau)."""
    f = F.normalize(feat, dim=-1)
    g = torch.Generator().manual_seed(seed)
    classes = y.unique()
    acc = {(T, tau): [0.0, 0.0] for T in temps for tau in taus}
    for _ in range(n_ep):
        cl = classes[torch.randperm(len(classes), generator=g)[:n_way]]
        sup, qry, qy = [], [], []
        for j, c in enumerate(cl):
            idx = (y == c).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=g)[: k_shot + q]]
            sup.append(idx[:k_shot]); qry.append(idx[k_shot:]); qy.append(torch.full((q,), j))
        qry, qy = torch.cat(qry), torch.cat(qy)
        proto = F.normalize(torch.stack([f[:, s].mean(1) for s in sup], 1), dim=-1)
        cos = torch.einsum("lqd,lnd->lqn", f[:, qry], proto)
        cor = cos.argmax(-1) == qy
        for T in temps:
            p = (T * cos).softmax(-1).max(-1).values
            for tau in taus:
                hit = p >= tau
                hit[-1] = True
                stop = hit.float().argmax(0)
                acc[(T, tau)][0] += cor[stop, torch.arange(len(qy))].float().mean().item() / n_ep
                acc[(T, tau)][1] += (stop + 1).float().mean().item() / n_ep
    return [{"temp": T, "tau": tau, "acc": a, "mean_loops": l} for (T, tau), (a, l) in acc.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dataset", choices=["cifar10", "cifar100"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", choices=["cifar10", "cifar100", "svhn"], required=True)
    ap.add_argument("--target_data", required=True)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--queries", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model, norm = load_model(args.model_dataset, Path(args.run))
    x, y, names = load_target(args.target, args.target_data)
    feat = features(model, norm, x, args.loops)
    res = {"model_dataset": args.model_dataset, "run": args.run, "target": args.target,
           "target_images": len(y), "feature": "head input (mean over patches of norm_f(coda(state)))",
           "similarity": "cosine to the class mean of L2-normalised support features",
           "episodes": args.episodes, "queries_per_class": args.queries, "results": []}
    for n_way in (2, 5, 10):
        for k in (1, 5, 10):
            g = torch.Generator().manual_seed(1000 * n_way + k)
            acc = episodes(feat, y, n_way, k, args.queries, args.episodes, g)
            res["results"].append({"n_way": n_way, "k_shot": k, "acc_by_loops": acc})
            print(n_way, "way", k, "shot", [round(a, 4) for a in acc], flush=True)
    res["early_exit_5way_5shot"] = early_exit_sweep(feat, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
