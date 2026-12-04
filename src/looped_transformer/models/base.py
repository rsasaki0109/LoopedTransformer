"""Shared embedding / output-head logic and the model output container."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .blocks import make_norm, sinusoidal_table
from .config import ModelConfig


@dataclass
class ModelOutput:
    logits: torch.Tensor
    # Number of shared-core iterations actually executed, per sample (LongTensor [B]).
    loops_used: torch.Tensor | None = None
    # Logits decoded after every loop iteration (only when requested).
    all_logits: list[torch.Tensor] = field(default_factory=list)


class SequenceModel(nn.Module):
    """Token embedding + (optional) absolute positions + final norm + LM head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb: nn.Embedding | None = None
        if cfg.pos_encoding == "learned":
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        elif cfg.pos_encoding == "sinusoidal":
            self.register_buffer(
                "pos_table", sinusoidal_table(cfg.max_seq_len, cfg.d_model), persistent=False
            )
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.norm_f = make_norm(cfg)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight

    def init_weights(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        if t > self.cfg.max_seq_len and self.cfg.pos_encoding in {"learned", "sinusoidal"}:
            raise ValueError(f"sequence length {t} > max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(t, device=idx.device))
        elif self.cfg.pos_encoding == "sinusoidal":
            x = x + self.pos_table[:t].to(x.dtype)
        return self.emb_drop(x)

    def decode_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm_f(h))

    def num_params(self, exclude_embedding: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if exclude_embedding and (name.startswith("tok_emb") or name.startswith("pos_emb")):
                continue
            total += p.numel()
        return total

    @property
    def is_looped(self) -> bool:
        return False
