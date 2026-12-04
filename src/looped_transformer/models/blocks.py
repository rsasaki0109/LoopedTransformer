"""Transformer building blocks (pre-norm), CPU friendly.

Attention uses :func:`torch.nn.functional.scaled_dot_product_attention`, which
dispatches to a fused CPU kernel (flash-attention style) when available.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: ModelConfig) -> nn.Module:
    return RMSNorm(cfg.d_model) if cfg.norm == "rmsnorm" else nn.LayerNorm(cfg.d_model)


def sinusoidal_table(n: int, dim: int, base: float = 10000.0) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(0, dim, 2, dtype=torch.float32)
    freq = torch.exp(-math.log(base) * i / dim)
    table = torch.zeros(n, dim)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq[: dim // 2])
    return table


class RotaryEmbedding(nn.Module):
    """RoPE with a lazily grown cos/sin cache (supports lengths beyond training)."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: tuple[int, torch.Tensor, torch.Tensor] | None = None

    def cos_sin(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cache is None or self._cache[0] < seq_len:
            t = torch.arange(max(seq_len, 64), dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            self._cache = (emb.shape[0], emb.cos(), emb.sin())
        _, cos, sin = self._cache
        return cos[:seq_len].to(dtype), sin[:seq_len].to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.causal = cfg.causal
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.rope = RotaryEmbedding(self.head_dim) if cfg.pos_encoding == "rope" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.rope is not None:
            cos, sin = self.rope.cos_sin(t, q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_ff is not None
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm block: ``x + s_a * Attn(LN(x))`` then ``x + s_m * MLP(LN(x))``.

    ``branch_scale`` implements residual scaling:

    * ``None``     -> s = 1
    * ``float``    -> fixed scalar (e.g. 1/sqrt(num_applications))
    * ``"learned"``-> per-channel LayerScale initialised to 0.1
    """

    def __init__(self, cfg: ModelConfig, branch_scale: float | str | None = None) -> None:
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = MultiHeadAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.fixed_scale: float | None = None
        self.gamma_attn: nn.Parameter | None = None
        self.gamma_mlp: nn.Parameter | None = None
        if branch_scale == "learned":
            self.gamma_attn = nn.Parameter(torch.full((cfg.d_model,), 0.1))
            self.gamma_mlp = nn.Parameter(torch.full((cfg.d_model,), 0.1))
        elif isinstance(branch_scale, (int, float)):
            self.fixed_scale = float(branch_scale)

    def _scale(self, y: torch.Tensor, gamma: nn.Parameter | None) -> torch.Tensor:
        if gamma is not None:
            return y * gamma
        if self.fixed_scale is not None:
            return y * self.fixed_scale
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._scale(self.drop(self.attn(self.ln1(x))), self.gamma_attn)
        x = x + self._scale(self.mlp(self.ln2(x)), self.gamma_mlp)
        return x
