"""ViT = patch embedding + (standard | looped) Transformer core + mean-pool classifier.

The cores are the sequence models of :mod:`looped_transformer.models`, unchanged. Only
the two ends differ:

* ``embed``: image [B, C, H, W] -> non-overlapping patches -> linear -> + learned 2D
  position embedding (the cores' own positions are switched off: ``pos_encoding: none``);
* ``decode_head``: final norm -> mean over patch tokens -> linear classifier.

So everything the looped core already supports (any loop count at test time, per-loop
decoding with ``return_all``, truncated BPTT, input injection, loop embeddings) works
for images too.
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn

from ..models.config import ModelConfig
from ..models.looped import LoopedTransformer
from ..models.standard import StandardTransformer


class _VisionEnds:
    """Mixin: replaces token embedding / LM head by patch embedding / pooled classifier."""

    def _init_vision(self, image_size: int, patch: int, channels: int) -> None:
        if image_size % patch:
            raise ValueError(f"image_size {image_size} not divisible by patch {patch}")
        d = self.cfg.d_model
        self.patch = patch
        self.n_patches = (image_size // patch) ** 2
        del self.tok_emb  # no tokens; the classifier head is not tied
        self.patch_emb = nn.Linear(channels * patch * patch, d)
        self.vis_pos = nn.Parameter(torch.zeros(1, self.n_patches, d))
        nn.init.normal_(self.patch_emb.weight, std=0.02)
        nn.init.zeros_(self.patch_emb.bias)
        nn.init.normal_(self.vis_pos, std=0.02)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        p = self.patch
        x = img.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, (h // p) * (w // p), c * p * p)

    def embed(self, idx: torch.Tensor, positions: torch.Tensor | None = None):
        x = self.patch_emb(self.patchify(idx)) + self.vis_pos
        return self.emb_drop(x), None

    def decode_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm_f(h).mean(dim=1))


class StandardViT(_VisionEnds, StandardTransformer):
    def __init__(self, cfg: ModelConfig, image_size: int = 32, patch: int = 4, channels: int = 3) -> None:
        StandardTransformer.__init__(self, cfg)
        self._init_vision(image_size, patch, channels)


class LoopedViT(_VisionEnds, LoopedTransformer):
    def __init__(self, cfg: ModelConfig, image_size: int = 32, patch: int = 4, channels: int = 3) -> None:
        LoopedTransformer.__init__(self, cfg)
        self._init_vision(image_size, patch, channels)


def build_vit(cfg: ModelConfig, image_size: int = 32, patch: int = 4, channels: int = 3):
    """``cfg.vocab_size`` is the number of classes. Positions come from the ViT itself."""
    cfg = replace(cfg, pos_encoding="none", causal=False)
    cls = StandardViT if cfg.arch == "standard" else LoopedViT
    return cls(cfg, image_size, patch, channels)
