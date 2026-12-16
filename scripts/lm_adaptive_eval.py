#!/usr/bin/env python
"""Phase 9 §3: per-token adaptive loop counts at generation time (KV cache), for the
TinyStories language models of ``scripts/train_lm.py``.

    python scripts/lm_adaptive_eval.py quality --data <dir> --runs <run> ... --out <json>
    python scripts/lm_adaptive_eval.py timing  --data <dir> --runs <run> ... --out <json>

``quality``: the validation windows are fed one token at a time through the KV cache
(``model.step`` / :func:`looped_transformer.halting.adaptive_step`), as in generation.
Each token stops after the first loop where its halting statistic passes the threshold
(at most the trained loop count). Later tokens then read the K/V of the loops it skipped
from its last executed loop (KV filling, Phase 7). Reported per rule: mean next-token
loss and mean loops per token, on ``--n_windows`` fixed windows of ``--seq`` tokens.
Rules:

* ``fixed`` T = 1..T_train: every token runs T loops (the reference curve);
* ``confidence`` tau: stop once the max softmax probability of the next token >= tau;
* ``output`` eps: stop once KL(p_t || p_{t-1}) between consecutive loops < eps;
* ``hidden`` eps: stop once the relative change of the loop state < eps (no decoding
  inside the loop, so no extra head cost).

``timing``: batch-1 greedy generation on 1 thread, ``--gen`` new tokens after each of 3
fixed prompts. Every configuration runs on every prompt, in a fresh random order per
round (``--rounds``), so timings are paired. Reported: mean ms per generated token
(prompt prefill excluded) and mean loops per token.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm import PROMPTS, batch, eval_starts, load_tokens  # noqa: E402

from looped_transformer.halting.adaptive import adaptive_step  # noqa: E402
from looped_transformer.models import build_model  # noqa: E402
from looped_transformer.models.config import ModelConfig  # noqa: E402
from looped_transformer.utils.env import environment_info  # noqa: E402

GRIDS = {
    "confidence": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "output": [1.0, 0.3, 0.1, 0.03, 0.01],
    "hidden": [0.5, 0.45, 0.4, 0.33, 0.3, 0.25],
}


def load(run: Path):
    r = json.loads((run / "result.json").read_text())
    m = build_model(ModelConfig.from_dict(r["config"]))
    m.load_state_dict(torch.load(run / "model.pt"))
    return m.eval(), r


@torch.no_grad()
def step(m, idx, cache, rule: str, thr: float | None, T: int):
    """One incremental step; returns (logits [B, t, V], loops used [B])."""
    if not m.is_looped:
        out = m.step(idx, cache)
        return out.logits, torch.zeros(idx.shape[0], dtype=torch.long)
    if rule == "fixed":  # the plain cached step (same output as the adaptive runner)
        out = m.step(idx, cache, num_loops=T)
    else:
        out = adaptive_step(m, idx, cache, rule, threshold=thr, max_loops=T)
    return out.logits, out.loops_used


@torch.no_grad()
def stream_loss(m, x, y, rule: str, thr: float | None, T: int) -> tuple[float, float]:
    cache = m.new_cache(x.shape[0], x.shape[1])
    nll, loops = 0.0, 0.0
    for p in range(x.shape[1]):
        lg, lu = step(m, x[:, p : p + 1], cache, rule, thr, T)
        nll += F.cross_entropy(lg[:, -1].float(), y[:, p], reduction="sum").item()
        loops += lu.float().sum().item()
    n = x.numel()
    return nll / n, loops / n


def quality(args) -> dict:
    torch.set_num_threads(args.threads)
    va = load_tokens(Path(args.data) / "valid.bin")
    x, y = batch(va, eval_starts(len(va), args.n_windows, args.seq), args.seq)
    res = {}
    for run in map(Path, args.runs):
        m, r = load(run)
        T = m.cfg.num_loops if m.is_looped else 1
        out = {"variant": r["variant"], "rules": []}
        rules = [("fixed", None, t) for t in range(1, T + 1)] if m.is_looped else [("fixed", None, 1)]
        if m.is_looped:
            rules += [(k, v, T) for k, vs in GRIDS.items() for v in vs]
        for rule, thr, tmax in rules:
            t0 = time.time()
            loss, ml = stream_loss(m, x, y, rule, thr, tmax)
            out["rules"].append({"rule": rule, "thr": thr, "max_loops": tmax, "loss": loss, "mean_loops": ml})
            print(run.name, rule, thr, tmax, round(loss, 4), round(ml, 3), f"{time.time() - t0:.0f}s", flush=True)
        res[str(run)] = out
    return res


@torch.no_grad()
def generate(m, tok, prompt: str, n: int, rule: str, thr, T: int) -> tuple[list[float], list[int], str]:
    ids = torch.tensor([tok.encode(prompt).ids])
    cache = m.new_cache(1, ids.shape[1] + n + 1)
    lg, _ = step(m, ids, cache, "fixed", None, T)  # prefill at the full loop count
    nxt = lg[0, -1].argmax().view(1, 1)
    ms, loops, out = [], [], [int(nxt)]
    for _ in range(n - 1):
        t0 = time.perf_counter()
        lg, lu = step(m, nxt, cache, rule, thr, T)
        nxt = lg[0, -1].argmax().view(1, 1)
        ms.append((time.perf_counter() - t0) * 1e3)
        loops.append(int(lu[0]))
        out.append(int(nxt))
    return ms, loops, tok.decode(ids[0].tolist() + out)


def timing(args) -> dict:
    from tokenizers import Tokenizer

    torch.set_num_threads(1)
    tok = Tokenizer.from_file(str(Path(args.data) / "tokenizer.json"))
    models = {}
    for run in map(Path, args.runs):
        m, r = load(run)
        models[r["variant"]] = m
    cfgs = []
    for name, m in models.items():
        if not m.is_looped:
            cfgs.append((name, "fixed", None, 1))
            continue
        cfgs += [(name, "fixed", None, t) for t in range(1, m.cfg.num_loops + 1)]
        cfgs += [(name, rule, thr, m.cfg.num_loops) for rule, thr in args.adaptive]
    rec = {c: {"ms": [], "loops": [], "text": {}} for c in cfgs}
    rng = random.Random(0)
    for _ in range(args.rounds):
        order = [(c, p) for c in cfgs for p in PROMPTS]
        rng.shuffle(order)
        for c, p in order:
            ms, lo, text = generate(models[c[0]], tok, p, args.gen, c[1], c[2], c[3])
            rec[c]["ms"] += ms[1:]  # drop the first step after prefill
            rec[c]["loops"] += lo[1:]
            rec[c]["text"][p] = text
    out = []
    for c, v in rec.items():
        out.append({"model": c[0], "rule": c[1], "thr": c[2], "max_loops": c[3],
                    "ms_mean": st.mean(v["ms"]), "ms_median": st.median(v["ms"]),
                    "mean_loops": st.mean(v["loops"]) if models[c[0]].is_looped else None,
                    "samples": v["text"]})
        print(out[-1]["model"], c[1], c[2], c[3], round(out[-1]["ms_mean"], 3), out[-1]["mean_loops"], flush=True)
    return {"configs": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["quality", "timing"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n_windows", type=int, default=64)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--adaptive", nargs="*", default=[],
                    type=lambda s: (s.split(":")[0], float(s.split(":")[1])),
                    help="rule:threshold, e.g. confidence:0.5 hidden:0.2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = quality(args) if args.mode == "quality" else timing(args)
    res = {"env": environment_info(), "args": {k: v for k, v in vars(args).items()}, **res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    np.random.seed(0)
    main()
