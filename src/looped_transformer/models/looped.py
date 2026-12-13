"""Looped (recurrent-depth) Transformer.

    tokens -> embed -> prelude -> e
    h_0 = e
    h_{t+1} = Core(inject(h_t, e) + loop_emb(t))        for t = 0 .. T-1   (Core weights shared)
    logits  = Head(Coda(h_T))

Training-efficiency switches (all per forward call, so a trainer can change them per batch):

* ``num_loops``         - number of core iterations (random-depth training samples this)
* ``bptt_loops``        - truncated backprop: only the last k iterations keep a graph
* ``grad_checkpoint``   - recompute each iteration in backward (activation memory O(1) in T)
* ``return_all``        - decode after every iteration (intermediate supervision / analysis)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .base import ModelOutput, SequenceModel
from .blocks import Rope, TransformerBlock, sinusoidal_table
from .cache import KVCache
from .config import ModelConfig


class LoopedTransformer(SequenceModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.prelude = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_prelude))
        if cfg.residual_scale == "fixed":
            scale: float | str | None = 1.0 / math.sqrt(cfg.n_shared * cfg.num_loops)
        elif cfg.residual_scale == "learned":
            scale = "learned"
        else:
            scale = None
        self.shared = nn.ModuleList(TransformerBlock(cfg, scale, cfg.core_mlp) for _ in range(cfg.n_shared))
        self.coda = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_coda))

        self.loop_emb: nn.Embedding | None = None
        if cfg.loop_embedding == "learned":
            self.loop_emb = nn.Embedding(cfg.max_loops, cfg.d_model)
        self.adapter: nn.Linear | None = None
        if cfg.input_injection == "concat":
            self.adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        # kv_source=input: project the core's K/V once per forward (False = per loop; for tests)
        self.precompute_kv = True
        self.init_weights()
        if self.loop_emb is not None:
            nn.init.zeros_(self.loop_emb.weight)

    @property
    def is_looped(self) -> bool:
        return True

    # -- pieces (also used by the adaptive-halting runner) -------------------------------
    def encode(
        self, idx: torch.Tensor, positions: torch.Tensor | None = None, cache: KVCache | None = None
    ) -> tuple[torch.Tensor, Rope | None]:
        e, rope = self.embed(idx, positions)
        for i, blk in enumerate(self.prelude):
            e = blk(e, rope, cache.layer(("pre", i)) if cache is not None else None)
        return e, rope

    def init_state(self, e: torch.Tensor) -> torch.Tensor:
        return e

    def _loop_signal(self, t: int, x: torch.Tensor) -> torch.Tensor | None:
        if self.cfg.loop_embedding == "learned":
            assert self.loop_emb is not None
            i = torch.tensor(min(t, self.cfg.max_loops - 1), device=x.device)
            return self.loop_emb(i)
        if self.cfg.loop_embedding == "sinusoidal":
            return sinusoidal_table(t + 1, self.cfg.d_model)[t].to(x.dtype)
        return None

    def loop_step(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        t: int,
        rope: Rope | None = None,
        cache: KVCache | None = None,
        ids: torch.Tensor | None = None,
        kv_slots: int | None = None,
        kv_pre: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """One core iteration. ``kv_pre`` (kv_source=input): per-shared-layer K/V from
        :meth:`core_kv`, computed once per forward/frame instead of once per loop. ``kv_slots`` (inference only, zero-shot KV sharing): loop t
        writes/reads cache slot ``t % kv_slots`` instead of its own, so past positions are
        seen through the K/V of the latest loop that used the slot."""
        inj = self.cfg.input_injection
        if inj == "add":
            x = h + e if t > 0 else h
        elif inj == "concat":
            assert self.adapter is not None
            x = self.adapter(torch.cat([h, e], dim=-1))
        else:
            x = h
        sig = self._loop_signal(t, x)
        if sig is not None:
            x = x + sig
        from_input = self.cfg.kv_source == "input"
        for j, blk in enumerate(self.shared):
            lc = None
            if cache is not None:
                key = ("core_in", j) if from_input else (
                    "core", t % kv_slots if kv_slots else t, j)
                lc = cache.layer(key)
            if from_input and kv_pre is not None:
                x = blk(x, rope, lc, ids, kv_pre=kv_pre[j], loop_idx=t)
            else:
                x = blk(x, rope, lc, ids, e if from_input else None, loop_idx=t)
        return x

    def core_kv(
        self, e: torch.Tensor, rope: Rope | None = None, cache: KVCache | None = None
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """kv_source=input: the shared core's K/V depend only on ``e``, so project them once
        (and write them to the cache once, for all streams) instead of at every loop."""
        if self.cfg.kv_source != "input" or not self.precompute_kv:
            return None
        out = []
        for j, blk in enumerate(self.shared):
            k, v = blk.attn.project_kv(blk.ln1(e), rope)
            if cache is not None:
                cache.layer(("core_in", j)).update(k, v)
            out.append((k, v))
        return out

    def decode(
        self,
        h: torch.Tensor,
        rope: Rope | None = None,
        cache: KVCache | None = None,
        ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for i, blk in enumerate(self.coda):
            h = blk(h, rope, cache.layer(("coda", i)) if cache is not None else None, ids)
        return self.decode_head(h)

    # -- main forward ------------------------------------------------------------------
    def forward(
        self,
        idx: torch.Tensor,
        positions: torch.Tensor | None = None,
        num_loops: int | None = None,
        bptt_loops: int | None = None,
        grad_checkpoint: bool = False,
        return_all: bool = False,
        decode_loops: Any = None,
        **_: Any,
    ) -> ModelOutput:
        """``decode_loops``: optional loop counts (1-based) whose decoded logits go into
        ``all_logits`` (a cheaper subset of ``return_all``)."""
        T = int(num_loops if num_loops is not None else self.cfg.num_loops)
        want = set(decode_loops) if decode_loops is not None else None
        e, rope = self.encode(idx, positions)
        h = self.init_state(e)
        kvp = self.core_kv(e, rope)
        n_nograd = 0
        if self.training and bptt_loops is not None and bptt_loops < T:
            n_nograd = T - bptt_loops
        all_logits = []
        for t in range(T):
            if t < n_nograd:
                with torch.no_grad():
                    h = self.loop_step(h, e, t, rope, kv_pre=kvp)
            elif grad_checkpoint and self.training:
                h = checkpoint(self.loop_step, h, e, t, rope, kv_pre=kvp, use_reentrant=False)
            else:
                h = self.loop_step(h, e, t, rope, kv_pre=kvp)
            if return_all or (want is not None and t + 1 in want):
                all_logits.append(self.decode(h, rope))
        loops = torch.full((idx.shape[0],), T, dtype=torch.long)
        return ModelOutput(logits=self.decode(h, rope), loops_used=loops, all_logits=all_logits)

    @torch.no_grad()
    def step(
        self, idx: torch.Tensor, cache: KVCache, num_loops: int | None = None,
        kv_slots: int | None = None, **_: Any,
    ) -> ModelOutput:
        """Incremental causal inference with a fixed loop count (see
        :func:`looped_transformer.halting.adaptive_step` for per-stream adaptive loops)."""
        T = int(num_loops if num_loops is not None else self.cfg.num_loops)
        t = idx.shape[1]
        e, rope = self.encode(idx, self.step_positions(cache, t), cache)
        h = self.init_state(e)
        kvp = self.core_kv(e, rope, cache)
        for i in range(T):
            h = self.loop_step(h, e, i, rope, cache, kv_slots=kv_slots, kv_pre=kvp)
        logits = self.decode(h, rope, cache)
        cache.advance(t)
        return ModelOutput(logits=logits, loops_used=torch.full((idx.shape[0],), T, dtype=torch.long))
