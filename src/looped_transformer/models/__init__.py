from .base import ModelOutput, SequenceModel
from .config import ModelConfig
from .looped import LoopedTransformer
from .standard import StandardTransformer


def build_model(cfg: ModelConfig) -> SequenceModel:
    """Instantiate a model from its config.

    ``universal`` is the Universal Transformer (Dehghani et al., 2019) without ACT:
    a single shared block applied ``num_loops`` times with a per-step timestep signal,
    i.e. a LoopedTransformer with no prelude/coda and a loop embedding.
    """
    if cfg.arch == "standard":
        return StandardTransformer(cfg)
    if cfg.arch == "universal":
        if cfg.n_prelude or cfg.n_coda or cfg.loop_embedding == "none":
            raise ValueError("universal: expects n_prelude=n_coda=0 and a loop_embedding")
        return LoopedTransformer(cfg)
    return LoopedTransformer(cfg)


__all__ = [
    "ModelConfig",
    "ModelOutput",
    "SequenceModel",
    "StandardTransformer",
    "LoopedTransformer",
    "build_model",
]
