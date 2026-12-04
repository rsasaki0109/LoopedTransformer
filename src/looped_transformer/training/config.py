"""Experiment configuration (YAML + dotted CLI overrides)."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from ..models.config import ModelConfig


@dataclass
class TaskConfig:
    name: str = "parity"
    train_min_n: int = 1
    train_max_n: int = 16
    eval_ns: list[int] = field(default_factory=lambda: [16, 24, 32])
    eval_samples: int = 1024
    positions: str = "absolute"  # absolute | segment (Abacus-style per-operand indices)
    curriculum: bool = False  # linearly grow max n from train_min_n over curriculum_frac of steps
    curriculum_frac: float = 0.5


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 64
    lr: float = 1e-3
    min_lr_frac: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    checkpoint_interval: int = 500
    time_budget_s: float | None = None  # stop after this much *training* wall time
    dtype: str = "fp32"  # fp32 | bf16 (autocast)
    # recurrent-depth specific
    loop_sampling: str = "fixed"  # fixed | uniform | lognormal_poisson
    loop_min: int = 1
    loop_max: int | None = None  # defaults to model.num_loops
    bptt_loops: int | None = None  # truncated backprop through the last k loops
    grad_checkpoint: bool = False
    intermediate_supervision: float = 0.0  # weight of mean loss over intermediate loops


@dataclass
class EvalConfig:
    eval_loops: list[int] = field(default_factory=list)  # extra loop counts for looped models
    adaptive: list[dict[str, Any]] = field(default_factory=list)  # [{criterion, threshold}]
    adaptive_max_loops: int | None = None
    latency_batch_sizes: list[int] = field(default_factory=lambda: [1, 64])
    latency_reps: int = 20


@dataclass
class ExperimentConfig:
    name: str = "debug"
    group: str = "default"
    seed: int = 0
    threads: int | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        d = copy.deepcopy(d)
        sub = {
            "model": ModelConfig.from_dict(d.pop("model", {})),
            "task": _build(TaskConfig, d.pop("task", {})),
            "train": _build(TrainConfig, d.pop("train", {})),
            "eval": _build(EvalConfig, d.pop("eval", {})),
        }
        return _build(cls, {**d, **sub})


def _build(cls, d: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**d)


def deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load YAML supporting ``extends: other.yaml`` (relative to the file)."""
    path = Path(path)
    with open(path) as f:
        d = _coerce_tree(yaml.safe_load(f) or {})
    parent = d.pop("extends", None)
    if parent:
        d = deep_update(load_yaml(path.parent / parent), d)
    return d


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """``["model.d_model=256", "train.steps=10"]`` -> nested dict (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for item in items:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override {item!r} must look like key=value")
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _coerce(yaml.safe_load(raw))
    return out


def _coerce(v: Any) -> Any:
    """YAML 1.1 parses ``3e-4`` as a string; turn numeric-looking strings into floats."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _coerce_tree(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _coerce_tree(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_coerce_tree(x) for x in v]
    return _coerce(v)
