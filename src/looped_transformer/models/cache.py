"""Key/value cache for incremental (streaming) causal inference.

One :class:`LayerCache` per *attention application*: a standard model has one per layer;
a looped model has one per (loop index, shared layer), because the same weights see a
different hidden state at every loop. The cache owns the shared write position
``length`` (number of tokens already processed, identical for all streams in the batch).

Adaptive per-sample loop counts (some streams halt after fewer loops at a step) leave the
caches of the skipped loops empty for that position. :meth:`KVCache.fill_skipped` then
copies the entry of the last loop the stream actually ran into the later loop slots
("KV sharing", as used for early exit by Geiping et al. 2025), so later tokens that run
more loops still have keys/values to attend to.
"""

from __future__ import annotations

from typing import Hashable

import torch


class LayerCache:
    def __init__(self, owner: "KVCache") -> None:
        self.owner = owner
        self.k: torch.Tensor | None = None  # [B, H, max_len, hd]
        self.v: torch.Tensor | None = None

    def _ensure(self, like: torch.Tensor) -> None:
        if self.k is None:
            b, h, _, hd = like.shape
            shape = (self.owner.batch_size, h, self.owner.max_len, hd)
            self.k = torch.zeros(shape, dtype=like.dtype, device=like.device)
            self.v = torch.zeros(shape, dtype=like.dtype, device=like.device)

    def update(
        self, k: torch.Tensor, v: torch.Tensor, ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new keys/values ([b, H, t, hd]) at the current position and return all
        keys/values up to and including them (for the selected streams ``ids``)."""
        self._ensure(k)
        assert self.k is not None and self.v is not None
        p, t = self.owner.length, k.shape[2]
        if p + t > self.owner.max_len:
            raise ValueError(f"KV cache full: {p}+{t} > {self.owner.max_len}")
        if ids is None:
            self.k[:, :, p : p + t] = k
            self.v[:, :, p : p + t] = v
            return self.k[:, :, : p + t], self.v[:, :, : p + t]
        self.k[ids, :, p : p + t] = k
        self.v[ids, :, p : p + t] = v
        return self.k[ids, :, : p + t], self.v[ids, :, : p + t]

    def read(self, ids: torch.Tensor | None, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys/values up to and including the ``t`` positions written at ``length``."""
        assert self.k is not None and self.v is not None
        end = self.owner.length + t
        if ids is None:
            return self.k[:, :, :end], self.v[:, :, :end]
        return self.k[ids, :, :end], self.v[ids, :, :end]


class KVCache:
    def __init__(self, batch_size: int, max_len: int) -> None:
        self.batch_size = batch_size
        self.max_len = max_len
        self.length = 0
        self.layers: dict[Hashable, LayerCache] = {}

    def layer(self, key: Hashable) -> LayerCache:
        if key not in self.layers:
            self.layers[key] = LayerCache(self)
        return self.layers[key]

    def advance(self, t: int) -> None:
        self.length += t

    @torch.no_grad()
    def fill_skipped(self, loops_used: torch.Tensor, max_loops: int, n_shared: int, t: int) -> None:
        """Copy the last executed loop's K/V into the slots of loops a stream skipped.

        Called *before* :meth:`advance`, for the ``t`` positions just written."""
        p = self.length
        for b in range(self.batch_size):
            last = int(loops_used[b]) - 1
            if last + 1 >= max_loops:
                continue
            for j in range(n_shared):
                src = self.layers.get(("core", last, j))
                if src is None or src.k is None:
                    continue
                for loop in range(last + 1, max_loops):
                    dst = self.layer(("core", loop, j))
                    dst._ensure(src.k)
                    assert dst.k is not None and dst.v is not None
                    dst.k[b, :, p : p + t] = src.k[b, :, p : p + t]
                    dst.v[b, :, p : p + t] = src.v[b, :, p : p + t]

    def nbytes(self) -> int:
        return sum(
            c.k.numel() * c.k.element_size() * 2 for c in self.layers.values() if c.k is not None
        )
