"""Evaluation on fixed, deterministic evaluation sets."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from ..data import IGNORE, Batch, Task
from ..halting import adaptive_forward

EVAL_SEED = 1_000_003


def eval_batches(task: Task, n: int, n_samples: int, batch_size: int = 256) -> list[Batch]:
    """Same samples for every model/run: generator seeded from (EVAL_SEED, n)."""
    g = torch.Generator().manual_seed(EVAL_SEED + 7919 * n)
    out, left = [], n_samples
    while left > 0:
        bs = min(batch_size, left)
        out.append(task.generate(bs, n, g))
        left -= bs
    return out


def _metrics(logits: torch.Tensor, batch: Batch) -> tuple[float, int, int, int, int]:
    tgt = batch.targets
    mask = tgt != IGNORE
    loss_sum = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=IGNORE,
        reduction="sum",
    ).item()
    pred = logits.argmax(-1)
    correct = (pred == tgt) & mask
    tok_correct = int(correct.sum())
    n_tok = int(mask.sum())
    seq_correct = int(((correct | ~mask).all(dim=1)).sum())
    return loss_sum, tok_correct, n_tok, seq_correct, tgt.shape[0]


def _summarise(acc: list[tuple[float, int, int, int, int]], loops: list[float]) -> dict[str, Any]:
    loss = sum(a[0] for a in acc)
    tc = sum(a[1] for a in acc)
    nt = sum(a[2] for a in acc)
    sc = sum(a[3] for a in acc)
    ns = sum(a[4] for a in acc)
    mean_loss = loss / max(nt, 1)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 50.0)),
        "token_acc": tc / max(nt, 1),
        "seq_acc": sc / max(ns, 1),
        "mean_loops": sum(loops) / max(len(loops), 1),
        "n_samples": ns,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    batches: list[Batch],
    num_loops: int | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    model.eval()
    acc, loops = [], []
    for b in batches:
        with torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            out = model(b.inputs, positions=b.positions, num_loops=num_loops)
        acc.append(_metrics(out.logits, b))
        if out.loops_used is not None:
            loops.extend(out.loops_used.float().tolist())
    return _summarise(acc, loops)


@torch.no_grad()
def evaluate_adaptive(
    model: torch.nn.Module,
    batches: list[Batch],
    criterion: str,
    threshold: float,
    max_loops: int,
) -> dict[str, Any]:
    model.eval()
    acc, loops = [], []
    for b in batches:
        out = adaptive_forward(
            model, b.inputs, criterion=criterion, threshold=threshold, max_loops=max_loops,
            output_mask=b.output_mask, positions=b.positions,
        )
        acc.append(_metrics(out.logits, b))
        assert out.loops_used is not None
        loops.extend(out.loops_used.float().tolist())
    res = _summarise(acc, loops)
    res["max_loops_used"] = max(loops) if loops else 0
    return res
