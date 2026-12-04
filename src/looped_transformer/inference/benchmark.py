"""Inference latency / throughput measurement on CPU."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch


@torch.no_grad()
def time_forward(
    model: torch.nn.Module,
    idx: torch.Tensor,
    reps: int = 20,
    warmup: int = 3,
    autocast_dtype: torch.dtype | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Median / p90 wall time of ``model(idx)``; returns ms and tokens/s."""
    model.eval()
    times = []
    for i in range(warmup + reps):
        t0 = time.perf_counter()
        with torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            model(idx, **kwargs)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
    times.sort()
    med = statistics.median(times)
    p90 = times[min(len(times) - 1, int(0.9 * len(times)))]
    return {
        "latency_ms_median": med * 1e3,
        "latency_ms_p90": p90 * 1e3,
        "tokens_per_s": idx.numel() / med,
        "batch_size": idx.shape[0],
        "seq_len": idx.shape[1],
        "reps": reps,
    }
