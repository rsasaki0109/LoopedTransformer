"""Frame language model with a *depth decoder* for multi-codebook (RVQ) frames.

Moshi-style factorisation (scaled down): a causal **temporal** Transformer turns the past
frames into a context z_t; a **depth decoder** then emits the Q codes of frame t one level
at a time, p(c_t) = prod_q p(c_{t,q} | z_t, c_{t,<q}).

Depth decoders compared (``depth``):

* ``parallel`` - no depth model: Q heads on z_t, codes predicted independently
  (ignores within-frame dependence between levels)
* ``std``      - ``depth_layers`` distinct causal blocks over the Q level positions
* ``loop``     - one shared causal block applied ``depth_loops`` times over the Q positions
  (same FLOPs as ``std`` with depth_layers = depth_loops; 1 block of parameters)
* ``recur``    - "loop index = codebook level": a single shared block applied *once per
  level* to a carried state, h_q = Block(h_{q-1} + emb(c_{q-1}) + pos_q); one block
  application per level and no attention over levels (cheapest)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RotaryEmbedding, TransformerBlock
from .cache import KVCache
from .config import ModelConfig

DEPTHS = ("parallel", "std", "loop", "recur")


class FrameLM(nn.Module):
    def __init__(
        self,
        levels: int,
        codes: int,
        d_model: int = 128,
        n_heads: int = 4,
        temporal_layers: int = 2,
        depth: str = "std",
        depth_layers: int = 2,
        depth_loops: int = 2,
        temporal_loops: int = 1,
    ) -> None:
        super().__init__()
        if depth not in DEPTHS:
            raise ValueError(f"depth must be one of {DEPTHS}")
        self.Q, self.K, self.depth = levels, codes, depth
        self.depth_loops = depth_loops
        # temporal_loops > 1: the temporal stack is ``temporal_layers`` shared blocks applied
        # ``temporal_loops`` times, with input injection (looped backbone)
        self.temporal_loops = temporal_loops
        tcfg = ModelConfig(arch="standard", vocab_size=1, d_model=d_model, n_heads=n_heads, causal=True)
        dcfg = ModelConfig(arch="standard", vocab_size=1, d_model=d_model, n_heads=n_heads, causal=True,
                           pos_encoding="none")
        self.code_emb = nn.Embedding(levels * codes, d_model)  # frame input: sum over levels
        self.bos = nn.Parameter(torch.zeros(d_model))
        self.rope = RotaryEmbedding(d_model // n_heads)
        self.temporal = nn.ModuleList(TransformerBlock(tcfg) for _ in range(temporal_layers))
        self.norm_t = nn.LayerNorm(d_model)
        self.depth_in = nn.Embedding(levels * codes, d_model)  # previous level's code
        self.depth_pos = nn.Embedding(levels, d_model)
        n_blocks = {"parallel": 0, "std": depth_layers, "loop": 1, "recur": 1}[depth]
        self.depth_blocks = nn.ModuleList(TransformerBlock(dcfg) for _ in range(n_blocks))
        self.norm_d = nn.LayerNorm(d_model)
        self.heads = nn.Parameter(torch.empty(levels, d_model, codes))
        self.offsets = torch.arange(levels) * codes
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    # ------------------------------------------------------------------ pieces
    def context(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [B, T, Q] -> z [B, T, d]: z_t summarises frames < t (shifted by one)."""
        b, t, _ = codes.shape
        frame = self.code_emb(codes + self.offsets).sum(2)  # [B, T, d]
        x = torch.cat([self.bos.expand(b, 1, -1), frame[:, :-1]], 1)
        rope = self.rope.cos_sin(t, x.dtype)
        e = x
        for i in range(self.temporal_loops):
            if i > 0:
                x = x + e
            for blk in self.temporal:
                x = blk(x, rope)
        return self.norm_t(x)

    def _depth_inputs(self, z: torch.Tensor, codes: torch.Tensor | None, q_len: int) -> torch.Tensor:
        """z [N, d], codes [N, >=q_len-1] -> depth inputs [N, q_len, d]."""
        u = z[:, None, :] + self.depth_pos.weight[:q_len][None]
        if q_len > 1:
            prev = self.depth_in(codes[:, : q_len - 1] + self.offsets[: q_len - 1])
            u = torch.cat([u[:, :1], u[:, 1:] + prev], 1)
        return u

    def _level_logits(self, h: torch.Tensor, q0: int = 0) -> torch.Tensor:
        """h [N, L, d] -> logits [N, L, K] with level-specific heads q0..q0+L-1."""
        heads = self.heads[q0 : q0 + h.shape[1]]
        return torch.einsum("nld,ldk->nlk", self.norm_d(h), heads)

    def depth_logits(self, z: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Teacher-forced: z [N, d], codes [N, Q] -> logits [N, Q, K]."""
        if self.depth == "parallel":
            return self._level_logits(z[:, None, :].expand(-1, self.Q, -1) + self.depth_pos.weight[None])
        u = self._depth_inputs(z, codes, self.Q)
        if self.depth == "recur":
            blk, h, out = self.depth_blocks[0], torch.zeros_like(z), []
            for q in range(self.Q):
                h = blk((h + u[:, q])[:, None])[:, 0]
                out.append(h)
            return self._level_logits(torch.stack(out, 1))
        h = u
        blocks = self.depth_blocks if self.depth == "std" else [self.depth_blocks[0]] * self.depth_loops
        for i, blk in enumerate(blocks):
            h = blk(h + (u if self.depth == "loop" and i > 0 else 0))  # loop: input injection
        return self._level_logits(h)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [B, T, Q] -> logits [B, T, Q, K] (teacher-forced in time and level)."""
        b, t, q = codes.shape
        z = self.context(codes).reshape(b * t, -1)
        return self.depth_logits(z, codes.reshape(b * t, q)).reshape(b, t, q, self.K)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def sample_frame(self, z: torch.Tensor, temperature: float = 1.0,
                     generator: torch.Generator | None = None, cached: bool = False) -> torch.Tensor:
        """Generate the Q codes of one frame from contexts z [N, d] -> codes [N, Q].
        temperature 0 = greedy. ``cached`` (std / loop): keep a KV cache over the level
        positions (one per block application) and process only the new level each step,
        instead of re-running the stack on the whole level prefix."""
        n = z.shape[0]
        codes = torch.zeros(n, self.Q, dtype=torch.long)

        def pick(logits: torch.Tensor) -> torch.Tensor:
            if temperature == 0:
                return logits.argmax(-1)
            p = F.softmax(logits / temperature, -1)
            return torch.multinomial(p, 1, generator=generator)[:, 0]

        if self.depth == "parallel":
            logits = self.depth_logits(z, codes)
            for q in range(self.Q):
                codes[:, q] = pick(logits[:, q])
            return codes
        if self.depth == "recur":
            h, blk = torch.zeros_like(z), self.depth_blocks[0]
            for q in range(self.Q):
                u = z + self.depth_pos.weight[q]
                if q > 0:
                    u = u + self.depth_in(codes[:, q - 1] + self.offsets[q - 1])
                h = blk((h + u)[:, None])[:, 0]
                codes[:, q] = pick(self._level_logits(h[:, None], q)[:, 0])
            return codes
        blocks = self.depth_blocks if self.depth == "std" else [self.depth_blocks[0]] * self.depth_loops
        if cached:
            cache = KVCache(n, self.Q)
            for q in range(self.Q):
                u = z + self.depth_pos.weight[q]
                if q > 0:
                    u = u + self.depth_in(codes[:, q - 1] + self.offsets[q - 1])
                u = u[:, None]
                h = u
                for i, blk in enumerate(blocks):
                    h = blk(h + (u if self.depth == "loop" and i > 0 else 0), cache=cache.layer(i))
                cache.advance(1)
                codes[:, q] = pick(self._level_logits(h, q)[:, 0])
            return codes
        # std / loop: re-run the causal depth stack on the growing level prefix
        blocks = self.depth_blocks if self.depth == "std" else [self.depth_blocks[0]] * self.depth_loops
        for q in range(self.Q):
            u = self._depth_inputs(z, codes, q + 1)
            h = u
            for i, blk in enumerate(blocks):
                h = blk(h + (u if self.depth == "loop" and i > 0 else 0))
            codes[:, q] = pick(self._level_logits(h[:, -1:], q)[:, 0])
        return codes

    def num_params(self, part: str = "all") -> int:
        mods = {"depth": [self.depth_blocks, self.depth_in, self.depth_pos, self.norm_d]}
        if part == "temporal":
            return sum(p.numel() for p in self.temporal.parameters())
        if part == "depth":
            return sum(p.numel() for m in mods["depth"] for p in m.parameters()) + self.heads.numel()
        return sum(p.numel() for p in self.parameters())
