"""Transformer building blocks (pre-norm), CPU friendly.

Attention uses :func:`torch.nn.functional.scaled_dot_product_attention`, which
dispatches to a fused CPU kernel (flash-attention style) when available.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import LayerCache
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

    def cos_sin(
        self, seq_len: int, dtype: torch.dtype, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns cos/sin shaped [B|1, 1, T, head_dim] (broadcast over heads)."""
        need = seq_len if positions is None else int(positions.max()) + 1
        if self._cache is None or self._cache[0] < need:
            t = torch.arange(max(need, 64), dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            self._cache = (emb.shape[0], emb.cos(), emb.sin())
        _, cos, sin = self._cache
        if positions is None:
            return cos[None, None, :seq_len].to(dtype), sin[None, None, :seq_len].to(dtype)
        return cos[positions][:, None].to(dtype), sin[positions][:, None].to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


Rope = tuple[torch.Tensor, torch.Tensor]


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

    def forward(
        self,
        x: torch.Tensor,
        rope: Rope | None = None,
        cache: "LayerCache | None" = None,
        ids: torch.Tensor | None = None,
        kv: torch.Tensor | None = None,
        kv_pre: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``kv``: compute keys/values from this tensor instead of ``x`` (same projection).

        ``kv_pre``: keys/values already projected (and rotated) by :meth:`project_kv`; with
        a ``cache`` they are assumed to be written there already and are read from it.

        ``cache``: incremental causal inference. ``x`` holds only the new tokens (whose
        RoPE tables ``rope`` already encode their absolute positions); keys/values are
        appended to the cache and the queries attend to everything cached so far.
        ``ids`` selects which streams of the cache's batch ``x`` belongs to."""
        b, t, d = x.shape
        if kv_pre is not None:
            w, bias = self.qkv.weight, self.qkv.bias
            q = F.linear(x, w[:d], None if bias is None else bias[:d])
            q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            if rope is not None:
                q = apply_rope(q, rope[0].to(q.dtype), rope[1].to(q.dtype))
            if cache is None:
                k, v = kv_pre
                y = F.scaled_dot_product_attention(
                    q, k, v, is_causal=self.causal, dropout_p=self.dropout if self.training else 0.0
                )
            else:
                k, v = cache.read(ids, t)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._offset_mask(t, k.shape[2]))
            return self.proj(y.transpose(1, 2).reshape(b, t, d))
        if kv is None:
            q, k, v = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            w, bias = self.qkv.weight, self.qkv.bias
            q = F.linear(x, w[:d], None if bias is None else bias[:d])
            q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k, v = F.linear(kv, w[d:], None if bias is None else bias[d:]).view(
                b, t, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype)), apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
        if cache is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=self.causal, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            if not self.causal:
                raise ValueError("KV-cache inference requires a causal model")
            k, v = cache.update(k, v, ids)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._offset_mask(t, k.shape[2]))
        return self.proj(y.transpose(1, 2).reshape(b, t, d))

    @staticmethod
    def _offset_mask(t: int, tk: int) -> torch.Tensor | None:
        """Chunked prefill: causal mask offset by the cached length (None for one token)."""
        if t == 1:
            return None
        return torch.arange(tk)[None, :] <= (tk - t + torch.arange(t))[:, None]

    def project_kv(self, kv_in: torch.Tensor, rope: Rope | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = kv_in.shape
        w, bias = self.qkv.weight, self.qkv.bias
        k, v = F.linear(kv_in, w[d:], None if bias is None else bias[d:]).view(
            b, t, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if rope is not None:
            k = apply_rope(k, rope[0].to(k.dtype), rope[1].to(k.dtype))
        return k, v


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_ff is not None
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class SparseMoE(nn.Module):
    """Top-1 (Switch-style) mixture of MLP experts. Each token runs only the expert its
    router picks, scaled by that expert's router probability, so the FLOPs per token are
    those of one MLP (plus the router). Training adds the Switch load-balancing loss
    ``E * sum_e f_e * P_e`` (f_e = fraction of tokens routed to e, P_e = mean router
    probability); it is stored in ``self.aux`` (one entry per call) for the trainer to
    collect with :func:`pop_aux_losses`. Also records the last routing in ``last_routes``."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.router = nn.Linear(cfg.d_model, cfg.moe_experts, bias=False)
        self.experts = nn.ModuleList(MLP(cfg) for _ in range(cfg.moe_experts))
        self.aux: list[torch.Tensor] = []
        self.last_routes: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, loop_idx: int | None = None) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        probs = self.router(flat).float().softmax(-1)
        gate, route = probs.max(-1)
        n_e = len(self.experts)
        self.last_routes = route.detach().view(x.shape[:-1])
        if flat.shape[0] == 1 and not self.training:  # one token (incremental decoding): no dispatch
            return (self.experts[int(route)](flat) * gate.unsqueeze(-1).to(flat.dtype)).view_as(x)
        counts = torch.bincount(route, minlength=n_e)
        order = route.argsort()
        out = torch.zeros_like(flat)
        groups = flat.index_select(0, order).split(counts.tolist())
        idx = order.split(counts.tolist())
        for e, (xg, ig) in enumerate(zip(groups, idx)):
            if xg.shape[0]:
                out.index_copy_(0, ig, self.experts[e](xg))
        out = out * gate.unsqueeze(-1).to(out.dtype)
        if self.training:
            frac = counts.float() / flat.shape[0]
            self.aux.append(n_e * (frac * probs.mean(0)).sum())
        return out.view_as(x)


class PerLoopMLP(nn.Module):
    """One MLP per loop index (the last one is reused beyond ``num_loops``)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.mlps = nn.ModuleList(MLP(cfg) for _ in range(cfg.num_loops))

    def forward(self, x: torch.Tensor, loop_idx: int | None = None) -> torch.Tensor:
        assert loop_idx is not None, "PerLoopMLP needs the loop index"
        return self.mlps[min(loop_idx, len(self.mlps) - 1)](x)


def pop_aux_losses(model: nn.Module) -> torch.Tensor | None:
    """Mean of the load-balancing losses stored by every :class:`SparseMoE` call since the
    last pop (``None`` if there were none); clears them."""
    ls = []
    for m in model.modules():
        if isinstance(m, SparseMoE):
            ls += m.aux
            m.aux = []
    return torch.stack(ls).mean() if ls else None


class TransformerBlock(nn.Module):
    """Pre-norm block: ``x + s_a * Attn(LN(x))`` then ``x + s_m * MLP(LN(x))``.

    ``branch_scale`` implements residual scaling:

    * ``None``     -> s = 1
    * ``float``    -> fixed scalar (e.g. 1/sqrt(num_applications))
    * ``"learned"``-> per-channel LayerScale initialised to 0.1
    """

    def __init__(self, cfg: ModelConfig, branch_scale: float | str | None = None, mlp: str = "dense") -> None:
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = MultiHeadAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp: nn.Module = {"dense": MLP, "moe": SparseMoE, "per_loop": PerLoopMLP}[mlp](cfg)
        self.loop_aware = mlp != "dense"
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

    def forward(
        self,
        x: torch.Tensor,
        rope: Rope | None = None,
        cache: "LayerCache | None" = None,
        ids: torch.Tensor | None = None,
        kv: torch.Tensor | None = None,
        kv_pre: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_idx: int | None = None,
    ) -> torch.Tensor:
        kv_n = self.ln1(kv) if kv is not None and kv_pre is None else None
        a = self.attn(self.ln1(x), rope, cache, ids, kv_n, kv_pre)
        x = x + self._scale(self.drop(a), self.gamma_attn)
        m = self.mlp(self.ln2(x), loop_idx) if self.loop_aware else self.mlp(self.ln2(x))
        x = x + self._scale(m, self.gamma_mlp)
        return x
