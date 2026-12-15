"""Standard (non-shared) Transformer used as the baseline."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .base import ModelOutput, SequenceModel
from .blocks import TransformerBlock
from .cache import KVCache
from .config import ModelConfig


class StandardTransformer(SequenceModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, None, cfg.core_mlp) for _ in range(cfg.n_layers))
        self.init_weights()

    def forward(
        self,
        idx: torch.Tensor,
        positions: torch.Tensor | None = None,
        grad_checkpoint: bool = False,
        return_all: bool = False,
        **_: Any,
    ) -> ModelOutput:
        h, rope = self.embed(idx, positions)
        all_logits = []
        for blk in self.blocks:
            if grad_checkpoint and self.training:
                h = checkpoint(blk, h, rope, use_reentrant=False)
            else:
                h = blk(h, rope)
            if return_all:
                all_logits.append(self.decode_head(h))
        loops = torch.full((idx.shape[0],), 1, dtype=torch.long)
        return ModelOutput(logits=self.decode_head(h), loops_used=loops, all_logits=all_logits)

    @torch.no_grad()
    def step(self, idx: torch.Tensor, cache: KVCache, **_: Any) -> ModelOutput:
        """Incremental causal inference: process only the new tokens ``idx`` ([B, t])."""
        t = idx.shape[1]
        h, rope = self.embed(idx, self.step_positions(cache, t))
        for i, blk in enumerate(self.blocks):
            h = blk(h, rope, cache.layer(("blk", i)))
        cache.advance(t)
        loops = torch.full((idx.shape[0],), 1, dtype=torch.long)
        return ModelOutput(logits=self.decode_head(h), loops_used=loops)
