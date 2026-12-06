"""Free-running streaming evaluation for the toy full-duplex task.

All sessions of one difficulty have the same length, so they run as a batch of streams in
lockstep through a KV cache, one frame per step. The model's own (greedy) output is fed
back as ``b_{t-1}``; the user channel is scripted. Since the ideal policy depends only on
the user channel, the reference stays defined even after the model makes a mistake.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch

from ..halting import adaptive_step
from .task import BC, NB, SIL, Session, encode

CATEGORIES = ("user_speaking", "turn_end", "system_speaking", "silence")


def frame_category(s: Session, t: int) -> str:
    if s.a[t] != SIL:
        return "user_speaking"
    if t in s.turn_ends:
        return "turn_end"
    if s.b[t] not in (SIL, BC):
        return "system_speaking"
    return "silence"


@torch.no_grad()
def run_streams(
    model: torch.nn.Module,
    sessions: list[Session],
    num_loops: int | None = None,
    adaptive: dict[str, Any] | None = None,
    kv_slots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Returns (predicted system channel [B, T], loops used [B, T], seconds per frame)."""
    model.eval()
    a = torch.tensor([s.a for s in sessions])
    B, T = a.shape
    cache = model.new_cache(B, T)
    b_prev = torch.full((B,), SIL, dtype=torch.long)
    preds = torch.zeros(B, T, dtype=torch.long)
    loops = torch.zeros(B, T, dtype=torch.long)
    t0 = time.perf_counter()
    for t in range(T):
        x = encode(a[:, t], b_prev)[:, None]
        if adaptive is not None:
            out = adaptive_step(model, x, cache, kv_slots=kv_slots, **adaptive)
        else:
            out = model.step(x, cache, num_loops=num_loops, kv_slots=kv_slots)
        b_prev = out.logits[:, -1, :NB].argmax(-1)
        preds[:, t] = b_prev
        loops[:, t] = out.loops_used
    return preds, loops, (time.perf_counter() - t0) / T


def metrics(sessions: list[Session], preds: torch.Tensor, loops: torch.Tensor) -> dict[str, Any]:
    ref = torch.tensor([s.b for s in sessions])
    a = torch.tensor([s.a for s in sessions])
    T = ref.shape[1]
    is_word = lambda x: (x != SIL) & (x != BC)  # noqa: E731
    user = a != SIL
    out: dict[str, Any] = {
        "frame_acc": float((preds == ref).float().mean()),
        "session_exact": float((preds == ref).all(1).float().mean()),
        # talking over the user (words, not backchannels, while the user speaks)
        "talk_over_rate": float((is_word(preds) & user).sum() / user.sum().clamp_min(1)),
    }
    resp_ok, onset_err, n_resp = 0, [], 0
    for i, s in enumerate(sessions):
        for onset, L, interrupted in s.responses:
            if interrupted or onset + L > T:
                continue
            n_resp += 1
            resp_ok += int(torch.equal(preds[i, onset : onset + L], ref[i, onset : onset + L]))
            # first spoken word in a window around the ideal onset
            lo, hi = max(onset - 2, 0), min(onset + L + 2, T)
            w = is_word(preds[i, lo:hi]).nonzero()
            onset_err.append(int(w[0]) + lo - onset if len(w) else None)
    found = [e for e in onset_err if e is not None]
    out["n_responses"] = n_resp
    out["response_exact"] = resp_ok / max(n_resp, 1)
    out["onset_on_time"] = sum(e == 0 for e in found) / max(n_resp, 1)
    out["onset_missed"] = sum(e is None for e in onset_err) / max(n_resp, 1)
    out["onset_mean_abs_err"] = statistics.fmean(abs(e) for e in found) if found else None
    stops = [int(preds[i, t] == SIL) for i, s in enumerate(sessions) for t in s.barge_ins]
    out["n_barge_ins"] = len(stops)
    out["barge_in_stop_rate"] = sum(stops) / max(len(stops), 1)
    bc_ref, bc_hat = ref == BC, preds == BC
    out["bc_recall"] = float((bc_ref & bc_hat).sum() / bc_ref.sum().clamp_min(1))
    out["bc_precision"] = float((bc_ref & bc_hat).sum() / bc_hat.sum().clamp_min(1))
    by_cat: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    for i, s in enumerate(sessions):
        for t in range(T):
            by_cat[frame_category(s, t)].append(int(loops[i, t]))
    out["mean_loops"] = float(loops.float().mean())
    out["mean_loops_by_category"] = {c: (statistics.fmean(v) if v else None) for c, v in by_cat.items()}
    return out


@torch.no_grad()
def frame_latency(model: torch.nn.Module, session: Session, reps: int = 3, **kw: Any) -> dict[str, float]:
    """Per-frame wall time of a single stream (batch 1), median and p99 over all frames."""
    times: list[float] = []
    for r in range(reps + 1):
        a = torch.tensor([session.a])
        cache = model.new_cache(1, a.shape[1])
        b_prev = torch.full((1,), SIL, dtype=torch.long)
        for t in range(a.shape[1]):
            x = encode(a[:, t], b_prev)[:, None]
            t0 = time.perf_counter()
            out = adaptive_step(model, x, cache, **kw["adaptive"]) if kw.get("adaptive") else \
                model.step(x, cache, num_loops=kw.get("num_loops"))
            b_prev = out.logits[:, -1, :NB].argmax(-1)
            if r > 0:  # first pass = warm-up
                times.append(time.perf_counter() - t0)
    times.sort()
    return {
        "frame_ms_median": 1e3 * times[len(times) // 2],
        "frame_ms_p99": 1e3 * times[min(len(times) - 1, int(0.99 * len(times)))],
        "frames": len(times),
    }
