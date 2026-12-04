"""Single-experiment runner: train -> evaluate -> benchmark -> write result.json.

Designed to run in a fresh process (``scripts/train.py``) so that peak-RSS numbers
are attributable to one experiment.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..data import IGNORE, get_task
from ..models import build_model
from ..models.config import ModelConfig
from ..utils import (
    ResourceMonitor,
    analytic_forward_flops,
    current_rss_mb,
    environment_info,
    measured_forward_flops,
    peak_rss_mb,
    set_seed,
    set_threads,
)
from ..utils.flops import block_flops
from ..inference import time_forward
from .config import ExperimentConfig
from .evaluate import eval_batches, evaluate, evaluate_adaptive

DTYPES = {"fp32": None, "bf16": torch.bfloat16}


# ----------------------------------------------------------------------------- helpers
def lr_at(step: int, cfg: ExperimentConfig, total: int, elapsed_s: float = 0.0) -> float:
    """Linear warmup then cosine decay to ``min_lr_frac``.

    With a wall-clock budget the decay progress is ``max(step fraction, time fraction)``
    so that every model finishes its schedule inside the budget (same-time comparison).
    """
    tc = cfg.train
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    prog = min(1.0, (step - tc.warmup_steps) / max(1, total - tc.warmup_steps))
    if tc.time_budget_s:
        prog = max(prog, min(1.0, elapsed_s / tc.time_budget_s))
    return tc.lr * (tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def sample_loops(cfg: ExperimentConfig, rng: random.Random) -> int:
    tc, mc = cfg.train, cfg.model
    hi = tc.loop_max or mc.num_loops
    if tc.loop_sampling == "fixed":
        return mc.num_loops
    if tc.loop_sampling == "uniform":
        return rng.randint(tc.loop_min, hi)
    if tc.loop_sampling == "lognormal_poisson":  # Geiping et al. 2025
        sigma = 0.5
        mean = (tc.loop_min + hi) / 2
        tau = rng.gauss(math.log(mean) - sigma**2 / 2, sigma)
        lam = math.exp(tau)
        # Knuth Poisson sampler (lam is small)
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= L:
                break
            k += 1
        return max(tc.loop_min, min(hi, k + 1))
    raise ValueError(tc.loop_sampling)


def sample_n(cfg: ExperimentConfig, step: int, total: int, rng: random.Random) -> int:
    t = cfg.task
    hi = t.train_max_n
    if t.curriculum:
        frac = min(1.0, step / max(1.0, t.curriculum_frac * total))
        hi = t.train_min_n + round(frac * (t.train_max_n - t.train_min_n))
    return rng.randint(t.train_min_n, hi)


def train_step_flops(mc: ModelConfig, tc, seq_len: int, T: int, batch: int) -> float:
    """Approximate training FLOPs of one step (forward + backward [+ recompute])."""
    fwd = analytic_forward_flops(mc, seq_len, T)
    if mc.arch == "standard":
        return 3.0 * fwd * batch
    blk = block_flops(mc, seq_len)
    k = T if tc.bptt_loops is None else min(T, tc.bptt_loops)
    nograd = (T - k) * mc.n_shared * blk
    grad_part = fwd - nograd
    total = fwd + 2 * grad_part
    if tc.grad_checkpoint:
        total += k * mc.n_shared * blk
    if tc.intermediate_supervision > 0:
        total += 3 * (T - 1) * (mc.n_coda * blk + 2 * seq_len * mc.d_model * mc.vocab_size)
    return float(total * batch)


def configure_vocab(cfg: ExperimentConfig) -> None:
    task = get_task(cfg.task.name, cfg.task.positions)
    cfg.model.vocab_size = task.vocab_size
    longest = max([cfg.task.train_max_n, *cfg.task.eval_ns])
    need = task.seq_len(longest)
    if cfg.model.max_seq_len < need:
        cfg.model.max_seq_len = need


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE
    )


# ----------------------------------------------------------------------------- main
def run_experiment(cfg: ExperimentConfig, out_dir: str | Path, resume: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    threads = set_threads(cfg.threads)
    set_seed(cfg.seed)
    configure_vocab(cfg)
    rss_before_model = current_rss_mb()
    task = get_task(cfg.task.name, cfg.task.positions)
    model = build_model(cfg.model)
    tc = cfg.train
    autocast_dtype = DTYPES[tc.dtype]

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tc.lr, betas=(0.9, 0.98),
    )
    g = torch.Generator().manual_seed(cfg.seed * 9973 + 17)
    rng = random.Random(cfg.seed)
    state = {"step": 0, "train_time_s": 0.0, "train_tokens": 0, "train_flops": 0.0, "log": []}

    ckpt_path = out / "checkpoint.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        g.set_state(ck["gen"])
        rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        state = ck["state"]
        print(f"[resume] from step {state['step']}")

    eval_sets = {n: eval_batches(task, n, cfg.task.eval_samples) for n in cfg.task.eval_ns}
    in_dist_n = cfg.task.train_max_n
    val_set = eval_sets.get(in_dist_n) or eval_batches(task, in_dist_n, min(512, cfg.task.eval_samples))

    def save_ckpt() -> None:
        torch.save(
            {
                "model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(),
                "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "state": state,
                "config": cfg.to_dict(),
            },
            ckpt_path,
        )

    def log_eval(step: int, train_loss: float, T: int) -> None:
        v = evaluate(model, val_set, autocast_dtype=autocast_dtype)
        row = {
            "step": step, "train_time_s": round(state["train_time_s"], 3), "train_loss": train_loss,
            "val_loss": v["loss"], "val_token_acc": v["token_acc"], "val_seq_acc": v["seq_acc"],
            "lr": opt.param_groups[0]["lr"], "loops": T, "train_flops": state["train_flops"],
        }
        state["log"].append(row)
        print(
            f"step {step:6d} | t {state['train_time_s']:7.1f}s | loss {train_loss:.4f} | "
            f"val {v['loss']:.4f} tok {v['token_acc']:.3f} seq {v['seq_acc']:.3f}",
            flush=True,
        )

    total = tc.steps
    running, n_running = 0.0, 0
    T = cfg.model.num_loops
    with ResourceMonitor() as mon:
        while state["step"] < total:
            if tc.time_budget_s is not None and state["train_time_s"] >= tc.time_budget_s:
                break
            step = state["step"]
            model.train()
            t0 = time.perf_counter()
            n = sample_n(cfg, step, total, rng)
            T = sample_loops(cfg, rng) if model.is_looped else 1
            batch = task.generate(tc.batch_size, n, g)
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step, cfg, total, state["train_time_s"])
            with torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
                o = model(
                    batch.inputs, positions=batch.positions, num_loops=T, bptt_loops=tc.bptt_loops,
                    grad_checkpoint=tc.grad_checkpoint,
                    return_all=tc.intermediate_supervision > 0,
                )
                loss = loss_fn(o.logits, batch.targets)
                if tc.intermediate_supervision > 0 and len(o.all_logits) > 1:
                    inter = torch.stack([loss_fn(lg, batch.targets) for lg in o.all_logits[:-1]])
                    loss = loss + tc.intermediate_supervision * inter.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            state["train_time_s"] += time.perf_counter() - t0
            L = batch.inputs.shape[1]
            state["train_tokens"] += tc.batch_size * L
            state["train_flops"] += train_step_flops(cfg.model, tc, L, T, tc.batch_size)
            running += loss.item()
            n_running += 1
            state["step"] = step + 1
            if state["step"] % tc.eval_interval == 0 or state["step"] == total:
                log_eval(state["step"], running / n_running, T)
                running, n_running = 0.0, 0
            if tc.checkpoint_interval and state["step"] % tc.checkpoint_interval == 0:
                save_ckpt()
        if n_running:
            log_eval(state["step"], running / n_running, T)
    save_ckpt()
    train_mon = mon.result
    assert train_mon is not None

    # ------------------------------------------------------------------ final evaluation
    model.eval()
    default_loops = cfg.model.num_loops if model.is_looped else None
    evals: dict[str, Any] = {}
    for n, bs in eval_sets.items():
        evals[str(n)] = evaluate(model, bs, autocast_dtype=autocast_dtype)
    loop_sweep: dict[str, Any] = {}
    if model.is_looped:
        for L in cfg.eval.eval_loops:
            loop_sweep[str(L)] = {
                str(n): evaluate(model, bs, num_loops=L, autocast_dtype=autocast_dtype)
                for n, bs in eval_sets.items()
            }
    adaptive: list[dict[str, Any]] = []
    if model.is_looped and cfg.eval.adaptive:
        max_l = cfg.eval.adaptive_max_loops or 2 * cfg.model.num_loops
        for spec in cfg.eval.adaptive:
            for n, bs in eval_sets.items():
                r = evaluate_adaptive(model, bs, spec["criterion"], spec.get("threshold", 0.0), max_l)
                adaptive.append({**spec, "n": n, "max_loops": max_l, **r})

    # ------------------------------------------------------------------ cost metrics
    sb = task.generate(1, in_dist_n, torch.Generator().manual_seed(0))
    seq_len = sb.inputs.shape[1]
    flops_measured = measured_forward_flops(model, sb.inputs, positions=sb.positions)
    flops_analytic = analytic_forward_flops(cfg.model, seq_len)
    latency = {}
    for bs in cfg.eval.latency_batch_sizes:
        lb = task.generate(bs, in_dist_n, torch.Generator().manual_seed(1))
        latency[str(bs)] = time_forward(
            model, lb.inputs, reps=cfg.eval.latency_reps, positions=lb.positions
        )

    n_params = model.num_params()
    state_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    in_dist = evals.get(str(in_dist_n)) or evaluate(model, val_set)
    final_train_loss = state["log"][-1]["train_loss"] if state["log"] else float("nan")

    result = {
        "name": cfg.name,
        "group": cfg.group,
        "config": cfg.to_dict(),
        "env": environment_info(),
        "threads": threads,
        "metrics": {
            "param_count": n_params,
            "param_count_non_embedding": model.num_params(exclude_embedding=True),
            "model_size_bytes": state_bytes,
            "effective_depth": cfg.model.effective_depth,
            "actual_loop_count": in_dist["mean_loops"] if model.is_looped else None,
            "train_steps": state["step"],
            "train_time_s": state["train_time_s"],
            "train_tokens": state["train_tokens"],
            "train_tokens_per_s": state["train_tokens"] / max(state["train_time_s"], 1e-9),
            "train_flops_estimate": state["train_flops"],
            "train_loss": final_train_loss,
            "val_loss": in_dist["loss"],
            "val_perplexity": in_dist["perplexity"],
            "val_token_acc": in_dist["token_acc"],
            "val_seq_acc": in_dist["seq_acc"],
            "flops_per_forward_measured": flops_measured,
            "flops_per_forward_analytic": flops_analytic,
            "seq_len_in_dist": seq_len,
            "rss_before_model_mb": rss_before_model,
            "peak_rss_train_mb": train_mon.peak_rss_mb,
            "peak_rss_process_mb": peak_rss_mb(),
            "train_cpu_util": train_mon.cpu_util,
            "train_wall_incl_eval_s": train_mon.wall_s,
            "inference": latency,
            "default_loops": default_loops,
        },
        "eval_by_n": evals,
        "eval_by_loops": loop_sweep,
        "adaptive": adaptive,
    }
    with open(out / "result.json", "w") as f:
        json.dump(result, f, indent=1)
    if state["log"]:
        with open(out / "train_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(state["log"][0].keys()))
            w.writeheader()
            w.writerows(state["log"])
    return result
