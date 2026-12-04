"""Standard (non-shared) Transformer used as the baseline."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .base import ModelOutput, SequenceModel
from .blocks import TransformerBlock
from .config import ModelConfig


class StandardTransformer(SequenceModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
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
