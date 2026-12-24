#!/usr/bin/env python
"""Few-shot accuracy and "none of these" rejection with CLIP image features (browser demo).

Reads L2-normalised embeddings written by docs/demo/looped-vit-teach/tools/embed_images.mjs
(the ONNX files and processor the page uses). The closed-set part runs the same episodes
(same seeds, same images) as fewshot_vit_demo.py. The open-set part adds queries from
classes that were not taught, and compares scores for "is this one of the taught things?".
Thresholds are chosen on one dataset and tested on another.

    python scripts/fewshot_clip_demo.py --emb_dir <dir> --dtype q8 --out results/demo_models/fewshot_clip_q8.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from fewshot_vit_demo import episodes  # noqa: E402

D = 512


def load(d: Path, name: str, dtype: str):
    y = torch.tensor(json.loads((d / f"full_{name}.json").read_text())["y"])
    f = torch.from_numpy(np.fromfile(d / f"emb_{name}_{dtype}.f32", dtype=np.float32).reshape(-1, D).copy())
    assert len(f) == len(y), (name, len(f), len(y))
    return F.normalize(f, dim=-1), y


def open_scores(f, y, mu, cohort, n_way, k, q, n_ep, seed):
    """Per method: scores of known queries (and whether the nearest class is right), and of unknown queries."""
    g = torch.Generator().manual_seed(seed)
    classes = y.unique()
    n_unk = min(n_way, len(classes) - n_way)
    spaces = {"raw": f, "centred": F.normalize(f - mu, dim=-1)}
    # similarity of every image to its 5 nearest "everyday photo" class means (none of them taught)
    top = (spaces["centred"] @ F.normalize(cohort, dim=-1).T).topk(5, -1).values.mean(-1)
    out = {}
    for _ in range(n_ep):
        cl = classes[torch.randperm(len(classes), generator=g)[: n_way + n_unk]]
        sup, kq, uq = [], [], []
        for j, c in enumerate(cl):
            idx = (y == c).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=g)[: k + q]]
            if j < n_way:
                sup.append(idx[:k])
                kq.append(idx[k:])
            else:
                uq.append(idx[k:])
        qy = torch.arange(n_way).repeat_interleave(q)
        kq, uq, sp = torch.cat(kq), torch.cat(uq), torch.stack(sup)
        for name, h in spaces.items():
            s = h[sp]  # [n_way, k, D]
            proto = F.normalize(s.mean(1), dim=-1)
            ck, cu = h[kq] @ proto.T, h[uq] @ proto.T
            # nearest single example instead of the class mean
            nk, nu = (h[kq] @ s.flatten(0, 1).T).max(-1).values, (h[uq] @ s.flatten(0, 1).T).max(-1).values
            ok = ck.argmax(-1) == qy
            m = {name + "_mean": (ck.max(-1).values, cu.max(-1).values), name + "_nearest": (nk, nu)}
            # average similarity to the examples: its scale does not depend on how many there are
            r = s.mean(1).norm(dim=-1)
            m[name + "_avg"] = (ck.max(-1).values * r[ck.argmax(-1)], cu.max(-1).values * r[cu.argmax(-1)])
            if name == "centred":
                m["cohort_mean"] = (ck.max(-1).values - top[kq], cu.max(-1).values - top[uq])
            if k > 1:  # similarity relative to how alike the taught examples are (leave-one-out)
                tot = s.sum(1, keepdim=True)
                loo = (s * F.normalize(tot - s, dim=-1)).sum(-1).mean(1)
                m[name + "_loo"] = (ck.max(-1).values - loo[ck.argmax(-1)], cu.max(-1).values - loo[cu.argmax(-1)])
            for mn, (a, b) in m.items():
                o = out.setdefault(mn, ([], [], []))
                o[0].append(a), o[1].append(ok), o[2].append(b)
    return {m: tuple(torch.cat(v) for v in o) for m, o in out.items()}


def auroc(pos, neg) -> float:
    order = torch.cat([pos, neg]).argsort().argsort().double() + 1
    n, m = len(pos), len(neg)
    return ((order[:n].sum() - n * (n + 1) / 2) / (n * m)).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--dtype", default="q8")
    ap.add_argument("--targets", nargs="+", default=["cifar10", "cifar100", "svhn", "imagenette", "imagewoof", "caltech101"])
    ap.add_argument("--open_pairs", nargs="*", default=["caltech101:imagenette", "caltech101:imagewoof", "caltech101:cifar10"],
                    help="calibration:test; mean vector and threshold come from the first")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    d = Path(args.emb_dir)
    data = {n: load(d, n, args.dtype) for n in args.targets}
    res = {"model": "Xenova/clip-vit-base-patch32", "dtype": args.dtype, "episodes": args.episodes,
           "queries_per_class": 15, "closed_set": {}, "open_set": []}
    for n, (f, y) in data.items():
        rows = []
        for n_way in (2, 5, 10):
            for k in (1, 5, 10):
                g = torch.Generator().manual_seed(1000 * n_way + k)
                a = episodes(f[None], y, n_way, k, 15, args.episodes, g)[0]
                rows.append({"n_way": n_way, "k_shot": k, "acc": a})
        res["closed_set"][n] = rows
        print(n, len(y), [(r["n_way"], r["k_shot"], round(r["acc"], 4)) for r in rows], flush=True)
    for pair in args.open_pairs:
        cal, test = pair.split(":")
        # half of the calibration classes give the average image and the cohort, the other half the threshold
        cf, cy = data[cal]
        a_half = cy % 2 == 0
        means = torch.stack([cf[cy == c].mean(0) for c in cy[a_half].unique()])
        mu = means.mean(0)
        cohort = means - mu
        for k in (1, 5, 10):
            a = open_scores(cf[~a_half], cy[~a_half], mu, cohort, 5, k, 15, 300, 11)
            b = open_scores(*data[test], mu, cohort, 5, k, 15, 300, 12)
            for m in b:
                thr = a[m][0].quantile(0.10).item()  # keeps 90 % of known queries on the calibration set
                s, ok, u = b[m]
                acc = s >= thr
                r = {"calibrated_on": cal, "tested_on": test, "n_known": 5, "n_unknown": 5, "k_shot": k, "score": m,
                     "auroc": auroc(s, u), "threshold": thr, "known_accepted": acc.float().mean().item(),
                     "known_correct": (acc & ok).float().mean().item(),
                     "known_correct_without_rejection": ok.float().mean().item(),
                     "unknown_rejected": (u < thr).float().mean().item()}
                res["open_set"].append(r)
                print(pair, f"k={k} {m:16s} auroc {r['auroc']:.3f} thr {thr:.3f} keep {r['known_accepted']:.3f} "
                      f"correct {r['known_correct']:.3f} reject {r['unknown_rejected']:.3f}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
