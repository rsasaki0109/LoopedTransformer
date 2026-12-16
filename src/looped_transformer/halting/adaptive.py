"""Inference-time adaptive loop control ("adaptive thinking") for LoopedTransformer.

Each sample in a batch halts independently. Halted samples are frozen and *removed
from the batch* for subsequent iterations, so the saved compute is real (not masked).

Criteria (``criterion``):

* ``fixed``       - always run ``max_loops`` (the compute budget)
* ``hidden``      - relative state change ||h_t - h_{t-1}|| / ||h_t|| < threshold
* ``output``      - KL(p_t || p_{t-1}) over output positions < threshold
* ``confidence``  - min over output positions of max_v p_t(v) >= threshold

``max_loops`` acts as the maximum compute budget for every criterion.
Learned halting (ACT / PonderNet) is a training-time mechanism and lives elsewhere.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.base import ModelOutput
from ..models.cache import KVCache
from ..models.looped import LoopedTransformer

CRITERIA = ("fixed", "hidden", "output", "confidence")


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x.mean(-1)
    m = mask.to(x.dtype)
    return (x * m).sum(-1) / m.sum(-1).clamp_min(1.0)


def _masked_min(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x.min(-1).values
    return x.masked_fill(~mask, float("inf")).min(-1).values


@torch.no_grad()
def adaptive_forward(
    model: LoopedTransformer,
    idx: torch.Tensor,
    criterion: str = "fixed",
    threshold: float = 1e-3,
    max_loops: int | None = None,
    min_loops: int = 1,
    output_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> ModelOutput:
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    T = int(max_loops or model.cfg.num_loops)
    b = idx.shape[0]
    e, rope = model.encode(idx, positions)

    def sub_rope(ids: torch.Tensor):
        if rope is None or rope[0].shape[0] == 1:
            return rope
        return rope[0][ids], rope[1][ids]

    h = model.init_state(e).clone()
    kvp = model.core_kv(e, rope)
    active = torch.ones(b, dtype=torch.bool)
    loops_used = torch.zeros(b, dtype=torch.long)
    prev_logp: torch.Tensor | None = None
    for t in range(T):
        ids = active.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            break
        h_prev = h[ids]
        r = sub_rope(ids)
        kvs = None if kvp is None else [(k[ids], v[ids]) for k, v in kvp]
        h_new = model.loop_step(h_prev, e[ids], t, r, kv_pre=kvs)
        h[ids] = h_new
        loops_used[ids] += 1
        if criterion == "fixed" or t + 1 < min_loops:
            if criterion in ("output",):
                prev_logp = _update_prev(prev_logp, model, h_new, ids, b, r)
            continue
        mask = output_mask[ids] if output_mask is not None else None
        if criterion == "hidden":
            delta = (h_new - h_prev).norm(dim=-1) / h_new.norm(dim=-1).clamp_min(1e-8)
            halt = _masked_mean(delta, mask) < threshold
        elif criterion == "confidence":
            p = F.softmax(model.decode(h_new, r).float(), dim=-1)
            halt = _masked_min(p.max(-1).values, mask) >= threshold
        else:  # output
            logp = F.log_softmax(model.decode(h_new, r).float(), dim=-1)
            if prev_logp is None:
                halt = torch.zeros(ids.numel(), dtype=torch.bool)
            else:
                old = prev_logp[ids]
                kl = (logp.exp() * (logp - old)).sum(-1)
                halt = _masked_mean(kl, mask) < threshold
            if prev_logp is None:
                prev_logp = torch.zeros(b, *logp.shape[1:])
            prev_logp[ids] = logp
        active[ids[halt]] = False
    return ModelOutput(logits=model.decode(h, rope), loops_used=loops_used)


def _update_prev(
    prev: torch.Tensor | None, model: LoopedTransformer, h: torch.Tensor, ids: torch.Tensor, b: int,
    rope=None,
) -> torch.Tensor:
    logp = F.log_softmax(model.decode(h, rope).float(), dim=-1)
    if prev is None:
        prev = torch.zeros(b, *logp.shape[1:])
    prev[ids] = logp
    return prev


@torch.no_grad()
def adaptive_step(
    model: LoopedTransformer,
    idx: torch.Tensor,
    cache: KVCache,
    criterion: str = "fixed",
    threshold: float = 1e-3,
    max_loops: int | None = None,
    min_loops: int = 1,
    kv_slots: int | None = None,
) -> ModelOutput:
    """Streaming counterpart of :func:`adaptive_forward`: process the new tokens ``idx``
    ([B, t], usually t=1 = one frame per stream) with a per-stream loop count.

    ``max_loops`` is the hard per-step compute budget (e.g. what fits in an 80 ms frame).
    Streams that halt early leave later-loop KV slots empty for this position; they are
    filled from the last executed loop (KV sharing, see :class:`KVCache`).
    The halting statistic is averaged (hidden/output) or minimised (confidence) over the
    ``t`` new positions."""
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    T = int(max_loops or model.cfg.num_loops)
    b, t = idx.shape
    e, rope = model.encode(idx, model.step_positions(cache, t), cache)
    h = model.init_state(e)
    kvp = model.core_kv(e, rope, cache)
    active = torch.ones(b, dtype=torch.bool)
    loops_used = torch.zeros(b, dtype=torch.long)
    prev_logp: torch.Tensor | None = None
    for i in range(T):
        if bool(active.all()):
            # every stream still runs (always the case at batch 1): no gather/scatter, and
            # the caches are read as views instead of advanced-indexing copies
            ids, sel = torch.arange(b), None
            h_prev = h
            h_new = model.loop_step(h, e, i, rope, cache, None, kv_slots, kv_pre=kvp)
            h = h_new
        else:
            ids = active.nonzero(as_tuple=True)[0]
            if ids.numel() == 0:
                break
            sel = ids
            h_prev = h[ids]
            h_new = model.loop_step(h_prev, e[ids], i, rope, cache, ids, kv_slots, kv_pre=kvp)
            h[ids] = h_new
        loops_used[ids] += 1
        if criterion == "fixed":
            continue
        if criterion == "hidden":
            delta = (h_new - h_prev).norm(dim=-1) / h_new.norm(dim=-1).clamp_min(1e-8)
            halt = delta.mean(-1) < threshold
        else:
            # coda K/V written here for this position are overwritten by the final decode
            logits = model.decode(h_new, rope, cache, sel).float()
            if criterion == "confidence":
                halt = F.softmax(logits, -1).max(-1).values.min(-1).values >= threshold
            else:
                logp = F.log_softmax(logits, -1)
                if prev_logp is None:
                    prev_logp = torch.zeros(b, *logp.shape[1:])
                    halt = torch.zeros(ids.numel(), dtype=torch.bool)
                else:
                    kl = (logp.exp() * (logp - prev_logp[ids])).sum(-1)
                    halt = kl.mean(-1) < threshold
                prev_logp[ids] = logp
        if i + 1 < min_loops:
            continue
        active[ids[halt]] = False
    if kv_slots is None and model.cfg.kv_source == "state":
        # per-loop caches: fill skipped loops (with slots/input K/V the latest write is
        # already what later tokens should read)
        cache.fill_skipped(loops_used, T, model.cfg.n_shared, t)
    logits = model.decode(h, rope, cache)
    cache.advance(t)
    return ModelOutput(logits=logits, loops_used=loops_used)
