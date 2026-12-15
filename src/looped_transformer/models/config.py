"""Model configuration shared by every architecture in this package."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for Standard / Looped / Universal Transformers.

    Layout of a recurrent-depth model::

        tokens -> embedding -> prelude (n_prelude unique blocks)
               -> [shared core: n_shared blocks] x num_loops   (weights tied across loops)
               -> coda (n_coda unique blocks) -> norm -> head

    A *standard* Transformer is the degenerate case ``n_prelude = n_coda = 0``,
    ``n_shared = n_layers``, ``num_loops = 1`` and is built by
    :class:`~looped_transformer.models.standard.StandardTransformer`.
    """

    arch: str = "looped"  # standard | looped | universal
    vocab_size: int = 32
    d_model: int = 128
    n_heads: int = 4
    d_ff: int | None = None  # defaults to 4 * d_model
    dropout: float = 0.0
    max_seq_len: int = 1024
    pos_encoding: str = "rope"  # rope | learned | sinusoidal | none
    causal: bool = False  # algorithmic tasks use bidirectional attention + output slots
    norm: str = "layernorm"  # layernorm | rmsnorm
    bias: bool = True
    tie_embeddings: bool = False

    # Standard Transformer
    n_layers: int = 4

    # Looped Transformer
    n_prelude: int = 0
    n_shared: int = 1
    n_coda: int = 0
    num_loops: int = 4
    max_loops: int = 64  # size of the learned loop-embedding table
    loop_embedding: str = "none"  # none | learned | sinusoidal
    input_injection: str = "add"  # none | add | concat
    residual_scale: str = "none"  # none | fixed | learned
    # Keys/values of the shared core's attention: "state" = from the current loop state
    # (one KV cache per loop); "input" = from the loop-invariant input e (one KV cache per
    # shared layer for all loops; train/inference consistent).
    kv_source: str = "state"  # state | input
    # MLP of the shared core blocks (looped) or of every block (standard): "dense" = one MLP; "moe" = top-1 sparse
    # mixture of ``moe_experts`` MLPs of width d_ff (same FLOPs per token, more params);
    # "per_loop" = loop t uses its own MLP (the control for "moe": as many MLPs, routed by
    # loop index instead of by token; looped only).
    core_mlp: str = "dense"  # dense | moe | per_loop
    moe_experts: int = 4

    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        if self.arch not in {"standard", "looped", "universal"}:
            raise ValueError(f"unknown arch {self.arch!r}")
        for name, allowed in (
            ("pos_encoding", {"rope", "learned", "sinusoidal", "none"}),
            ("norm", {"layernorm", "rmsnorm"}),
            ("loop_embedding", {"none", "learned", "sinusoidal"}),
            ("input_injection", {"none", "add", "concat"}),
            ("residual_scale", {"none", "fixed", "learned"}),
            ("kv_source", {"state", "input"}),
            ("core_mlp", {"dense", "moe", "per_loop"}),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r} not in {sorted(allowed)}")
        if self.arch == "standard" and self.core_mlp == "per_loop":
            raise ValueError("core_mlp='per_loop' needs a looped model")

    @property
    def effective_depth(self) -> int:
        """Number of block applications in one forward pass at the default loop count."""
        if self.arch == "standard":
            return self.n_layers
        return self.n_prelude + self.n_shared * self.num_loops + self.n_coda

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**d)
