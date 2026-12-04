"""Post-training quantization helpers (Phase 4 preview).

* :func:`dynamic_int8` - real INT8 kernels (``torch.ao`` dynamic quantization of
  ``nn.Linear``; activations quantized on the fly). Measures *speed and accuracy*.
* :func:`fake_quantize_weights` - per-output-channel symmetric weight rounding to
  ``bits`` (e.g. 4) kept in FP32. Measures *accuracy only*: PyTorch has no portable
  CPU INT4 matmul kernel, so INT4 speed is not claimed anywhere in this repo.
"""

from __future__ import annotations

import copy
import warnings

import torch
import torch.nn as nn


def dynamic_int8(model: nn.Module) -> nn.Module:
    from torch.ao.quantization import quantize_dynamic

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def fake_quantize_weights(model: nn.Module, bits: int, include_embedding: bool = False) -> nn.Module:
    q = copy.deepcopy(model).eval()
    qmax = 2 ** (bits - 1) - 1
    for mod in q.modules():
        if isinstance(mod, nn.Linear) or (include_embedding and isinstance(mod, nn.Embedding)):
            w = mod.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
            w.copy_((w / scale).round().clamp(-qmax - 1, qmax) * scale)
    return q


def quantized_size_bytes(model: nn.Module, bits: int) -> int:
    """Storage of Linear weights at ``bits`` (+fp32 per-channel scales); rest stays fp32."""
    total = 0
    seen: set[int] = set()
    for mod in model.modules():
        for name, p in mod.named_parameters(recurse=False):
            if id(p) in seen:
                continue
            seen.add(id(p))
            if isinstance(mod, nn.Linear) and name == "weight":
                total += p.numel() * bits // 8 + p.shape[0] * 4
            else:
                total += p.numel() * 4
    return total


__all__ = ["dynamic_int8", "fake_quantize_weights", "quantized_size_bytes"]
