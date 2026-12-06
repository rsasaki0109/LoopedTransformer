"""Synthetic "codec" frames: a continuous latent per frame, tokenised by residual VQ.

Stand-in for neural-codec tokens (Moshi/Mimi-style: Q codebooks per frame, coarse to fine)
so that depth decoders can be compared on CPU without audio.

* Latent x_t in R^D: D/2 independent 2-D oscillators. A hidden *mode* m_t picks the set of
  angular frequencies; with probability ``p_switch`` per frame the mode jumps to a random
  other mode. Hence the next frame is multimodal given the past (which mode comes next is
  uncertain), while each mode is predictable.
* Residual VQ: Q levels of K codes. Level 1 quantises x, level q quantises the residual
  left after levels < q. Codebooks are fitted once with k-means (fixed seed) on samples.
  The levels are therefore strongly dependent within a frame: which level-2 code is
  right depends on which level-1 code was chosen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class RVQSpec:
    dim: int = 8
    levels: int = 4
    codes: int = 16
    n_modes: int = 4
    p_switch: float = 0.1
    noise: float = 0.02
    seed: int = 1234


class RVQData:
    def __init__(self, spec: RVQSpec | None = None) -> None:
        self.spec = s = spec or RVQSpec()
        g = torch.Generator().manual_seed(s.seed)
        # per mode, one angular frequency per oscillator
        self.freqs = 0.15 + 0.6 * torch.rand(s.n_modes, s.dim // 2, generator=g)
        self.codebooks = self._fit(g)

    # ------------------------------------------------------------------ latent process
    def latents(self, batch: int, frames: int, g: torch.Generator) -> torch.Tensor:
        s = self.spec
        osc = s.dim // 2
        phase = 2 * math.pi * torch.rand(batch, osc, generator=g)
        amp = 0.6 + 0.4 * torch.rand(batch, osc, generator=g)
        mode = torch.randint(0, s.n_modes, (batch,), generator=g)
        out = torch.empty(batch, frames, s.dim)
        for t in range(frames):
            x = torch.stack([amp * torch.cos(phase), amp * torch.sin(phase)], -1).reshape(batch, s.dim)
            out[:, t] = x + s.noise * torch.randn(batch, s.dim, generator=g)
            switch = torch.rand(batch, generator=g) < s.p_switch
            new = (mode + torch.randint(1, s.n_modes, (batch,), generator=g)) % s.n_modes
            mode = torch.where(switch, new, mode)
            phase = phase + self.freqs[mode]
        return out

    # ------------------------------------------------------------------ residual VQ
    def _fit(self, g: torch.Generator, n: int = 20000, iters: int = 25) -> torch.Tensor:
        s = self.spec
        r = self.latents(n // 50, 50, g).reshape(-1, s.dim)
        books = []
        for _ in range(s.levels):
            c = r[torch.randperm(r.shape[0], generator=g)[: s.codes]].clone()
            for _ in range(iters):
                a = torch.cdist(r, c).argmin(1)
                for k in range(s.codes):
                    sel = r[a == k]
                    if len(sel):
                        c[k] = sel.mean(0)
            books.append(c)
            r = r - c[torch.cdist(r, c).argmin(1)]
        return torch.stack(books)  # [Q, K, D]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[..., D] -> codes [..., Q]."""
        r = x.reshape(-1, self.spec.dim)
        codes = []
        for c in self.codebooks:
            k = torch.cdist(r, c).argmin(1)
            codes.append(k)
            r = r - c[k]
        return torch.stack(codes, -1).reshape(*x.shape[:-1], self.spec.levels)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [..., Q] -> latent [..., D] (sum of the chosen code vectors)."""
        return sum(self.codebooks[q][codes[..., q]] for q in range(self.spec.levels))

    def batch(self, batch: int, frames: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.latents(batch, frames, g)
        return x, self.encode(x)
