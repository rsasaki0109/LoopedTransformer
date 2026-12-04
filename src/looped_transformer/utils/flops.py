"""FLOP accounting.

Two numbers are reported for every model:

* ``measured`` - counted by :class:`torch.utils.flop_counter.FlopCounterMode` on a real
  forward pass (matmul / attention FLOPs; elementwise ops are not counted).
* ``analytic`` - closed-form estimate, used as a cross-check.

Training FLOPs are approximated as 3x forward (forward + 2x backward). Truncated
backprop and checkpointing change this; the trainer accounts for them explicitly.
"""

from __future__ import annotations

import torch
from torch.utils.flop_counter import FlopCounterMode

from ..models.config import ModelConfig


@torch.no_grad()
def measured_forward_flops(model: torch.nn.Module, idx: torch.Tensor, **kwargs) -> int:
    was_training = model.training
    model.eval()
    counter = FlopCounterMode(display=False)
    with counter:
        model(idx, **kwargs)
    model.train(was_training)
    return int(counter.get_total_flops())


def block_flops(cfg: ModelConfig, seq_len: int) -> int:
    """Forward FLOPs of one Transformer block for one sequence (2 FLOPs per MAC)."""
    d, f, t = cfg.d_model, cfg.d_ff, seq_len
    assert f is not None
    linear = 2 * t * (3 * d * d + d * d + 2 * d * f)
    attn = 2 * 2 * t * t * d  # QK^T and AV
    return linear + attn


def analytic_forward_flops(cfg: ModelConfig, seq_len: int, num_loops: int | None = None) -> int:
    if cfg.arch == "standard":
        n_blocks = cfg.n_layers
        extra = 0
    else:
        loops = num_loops if num_loops is not None else cfg.num_loops
        n_blocks = cfg.n_prelude + cfg.n_coda + cfg.n_shared * loops
        extra = 2 * seq_len * 2 * cfg.d_model * cfg.d_model * loops if cfg.input_injection == "concat" else 0
    head = 2 * seq_len * cfg.d_model * cfg.vocab_size
    return n_blocks * block_flops(cfg, seq_len) + head + extra
