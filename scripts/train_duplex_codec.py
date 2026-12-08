#!/usr/bin/env python
"""Phase 7.5b: two-stream (duplex) FrameLM on pseudo-dialogue Mimi tokens.

    python scripts/train_duplex_codec.py --train <train.pt> --val <val.pt> --test <test.pt> --sweep

Data from ``scripts/make_pseudo_dialogue.py``: codes [N, T, 2, Q], two speakers on two
channels. In every window one channel is the *agent* (the stream whose NLL is reported) and
the other the *user*. Training draws the role at random; evaluation uses both roles of every
window.

Models:
* ``mono_*``   - FrameLM over the agent stream only (Q levels): it cannot hear the user.
* ``listen_*`` - input as ``duplex``, but the loss covers only the agent's Q codes: the model
  hears the user but does not have to predict the user.
* ``duplex_*`` - FrameLM over [agent Q codes, user Q codes] = 2Q levels per frame
  (Moshi-style ordering: the agent's codes of frame t are predicted before the user's).
  The temporal input of frame t sums the embeddings of both streams, so the agent
  prediction at frame t sees both streams up to frame t-1.

Both give p(agent codes of frame t | ...). ``mono`` conditions on the agent's past only;
``duplex`` also conditions on the user's past. The difference is what "listening" is worth.

Reported on test, with the best-validation checkpoint:
* agent NLL bits/frame (sum of the agent's Q codes), overall and by frame type:
  - speech: the agent is in a turn;
  - silence: the agent is not in a turn;
  - onset: the first frame of an agent turn;
  - onset4: the first 4 frames of an agent turn;
  - pre_onset4: the 4 frames before an agent turn starts;
* user NLL bits/frame (duplex only).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from looped_transformer.models.depth_decoder import FrameLM
from looped_transformer.utils.env import environment_info, machine_id
from looped_transformer.utils.monitor import ResourceMonitor

VARIANTS = {
    "mono_recur": dict(mode="mono", depth="recur"),
    "duplex_std_d1": dict(mode="duplex", depth="std", layers=1),
    "duplex_std_d2": dict(mode="duplex", depth="std", layers=2),
    "duplex_recur": dict(mode="duplex", depth="recur"),
    "listen_recur": dict(mode="listen", depth="recur"),
}
LN2 = float(torch.log(torch.tensor(2.0)))


def view(codes: torch.Tensor, role: torch.Tensor, mode: str) -> torch.Tensor:
    """codes [B, T, 2, Q], role [B] (agent channel) -> model input [B, T, Q or 2Q]."""
    idx = torch.arange(len(codes))
    agent, user = codes[idx, :, role], codes[idx, :, 1 - role]
    return agent if mode == "mono" else torch.cat([agent, user], -1)


def frame_masks(active: torch.Tensor, onset: torch.Tensor, role: torch.Tensor,
                pause: torch.Tensor | None = None, resume: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """active / onset / pause / resume [B, T, 2], role [B] -> agent frame-type masks [B, T].

    With mid-turn pauses (``pause`` given) also:
    * resume     - first frame after one of the agent's own mid-turn pauses
    * user_pause - the user is inside a mid-turn pause (and will continue); the agent is silent
    * gap        - nobody speaks and nobody is inside a mid-turn pause: after a turn has ended,
                   before the next one starts (or before the first turn)
    """
    idx = torch.arange(len(active))
    act, on = active[idx, :, role], onset[idx, :, role].float()
    k = torch.ones(1, 1, 4)
    # onset4: onset in frames t-3..t ; pre_onset4: onset in frames t+1..t+4
    on4 = F.conv1d(F.pad(on[:, None], (3, 0)), k)[:, 0] > 0
    pre4 = F.conv1d(F.pad(on[:, None], (0, 4))[:, :, 1:], k)[:, 0] > 0
    m = {"speech": act, "silence": ~act, "onset": on > 0, "onset4": on4, "pre_onset4": pre4 & ~act}
    if pause is not None:
        u_act, a_pause, u_pause = active[idx, :, 1 - role], pause[idx, :, role], pause[idx, :, 1 - role]
        m["resume"] = resume[idx, :, role]
        m["user_pause"] = u_pause & ~act
        m["gap"] = ~act & ~u_act & ~a_pause & ~u_pause
    return m


EXTRA = ("pause", "resume")


def eval_windows(d: dict, frames: int) -> dict[str, torch.Tensor]:
    """Non-overlapping windows x both roles."""
    T = d["codes"].shape[1]
    keys = ["codes", "active", "onset"] + [k for k in EXTRA if k in d]
    out = {k: [] for k in keys + ["role"]}
    for s in range(0, T - frames + 1, frames):
        for r in (0, 1):
            for k in keys:
                out[k].append(d[k][:, s : s + frames])
            out["role"].append(torch.full((len(d["codes"]),), r))
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def evaluate(model: FrameLM, ev: dict, mode: str, q: int, bs: int = 32) -> dict:
    model.eval()
    agent, agent1, user, masks = [], [], [], []
    for i in range(0, len(ev["codes"]), bs):
        role = ev["role"][i : i + bs]
        x = view(ev["codes"][i : i + bs].long(), role, mode)
        lg = model(x)
        nll = F.cross_entropy(lg.reshape(-1, model.K), x.reshape(-1), reduction="none").reshape(x.shape) / LN2
        agent.append(nll[..., :q].sum(-1))
        agent1.append(nll[..., 0])
        if mode == "duplex":
            user.append(nll[..., q:].sum(-1))
        extra = {k: ev[k][i : i + bs] for k in EXTRA if k in ev}
        masks.append(frame_masks(ev["active"][i : i + bs], ev["onset"][i : i + bs], role, **extra))
    agent, agent1 = torch.cat(agent), torch.cat(agent1)
    m = {k: torch.cat([x[k] for x in masks]) for k in masks[0]}
    res = {"agent_nll_bits_per_frame": float(agent.mean()),
           "agent_by_type": {k: float(agent[v].mean()) for k, v in m.items()},
           "agent_level1_by_type": {k: float(agent1[v].mean()) for k, v in m.items()},
           "frames_by_type": {k: int(v.sum()) for k, v in m.items()}, "eval_windows": len(agent)}
    if user:
        res["user_nll_bits_per_frame"] = float(torch.cat(user).mean())
    return res


def run(args) -> None:
    out = Path(args.out)
    if (out / "result.json").exists():
        print(f"skip {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tr, va, te = torch.load(args.train), torch.load(args.val), torch.load(args.test)
    val, test = eval_windows(va, args.frames), eval_windows(te, args.frames)
    trc, N, T = tr["codes"], tr["codes"].shape[0], tr["codes"].shape[1]
    q, K = trc.shape[-1], 2048
    model = FrameLM(levels=q if args.mode == "mono" else 2 * q, codes=K, d_model=args.d_model,
                    n_heads=args.heads, temporal_layers=args.tlayers, depth=args.depth,
                    depth_layers=args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    g = torch.Generator().manual_seed(args.seed * 9973 + 5)
    log, best, start, prior_s, resumed = [], (float("inf"), 0, None), 1, 0.0, 0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        g.set_state(st["g"])
        log, best, start, prior_s, resumed = st["log"], st["best"], st["step"] + 1, st["time_s"], st["resumed"] + 1
        print(f"resumed at step {start}", flush=True)
    with ResourceMonitor() as mon:
        t0 = time.time()
        for step in range(start, args.steps + 1):
            model.train()
            i = torch.randint(N, (args.batch,), generator=g)
            s = torch.randint(T - args.frames + 1, (args.batch,), generator=g)
            role = torch.randint(2, (args.batch,), generator=g)
            c = torch.stack([trc[a, b : b + args.frames] for a, b in zip(i.tolist(), s.tolist())]).long()
            x = view(c, role, args.mode)
            lg = model(x)
            if args.mode == "listen":  # input both streams, loss on the agent's codes only
                lg, x = lg[..., :q, :], x[..., :q]
            loss = F.cross_entropy(lg.reshape(-1, K), x.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate(model, val, args.mode, q)
                log.append({"step": step, "train_loss": loss.item(),
                            "val_agent_nll_bits": ev["agent_nll_bits_per_frame"],
                            "val_user_nll_bits": ev.get("user_nll_bits_per_frame")})
                print(json.dumps(log[-1]), flush=True)
                if ev["agent_nll_bits_per_frame"] < best[0]:
                    best = (ev["agent_nll_bits_per_frame"], step,
                            {k: v.detach().clone() for k, v in model.state_dict().items()})
            if args.checkpoint and (step % args.ckpt_every == 0 or step % args.eval_every == 0):
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                                "sched": sched.state_dict(), "g": g.get_state(), "log": log, "best": best,
                                "step": step, "time_s": prior_s + time.time() - t0, "resumed": resumed},
                               ckpt.with_suffix(".tmp"))
                    ckpt.with_suffix(".tmp").replace(ckpt)
    last = evaluate(model, test, args.mode, q)
    model.load_state_dict(best[2])
    res = {"name": out.name, "args": vars(args), "env": environment_info(),
           "data_meta": {"train": tr["meta"], "val": va["meta"], "test": te["meta"]},
           "eval_windows_val": len(val["codes"]), "last": last, "best_step": best[1],
           "best_val_agent_nll_bits": best[0], "train_dialogues": N,
           "params_total": model.num_params(), "params_depth": model.num_params("depth"),
           "params_temporal": model.num_params("temporal"),
           "train_time_s": prior_s + mon.result.wall_s, "resumed": resumed,
           "peak_rss_mb": mon.result.peak_rss_mb, "log": log, **evaluate(model, test, args.mode, q)}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in res.items() if k not in ("env", "args", "log", "data_meta")}, indent=1))


def sweep(args) -> None:
    root = Path(args.root) / os.environ.get("LT_MACHINE_ID", machine_id())
    jobs = []
    for seed in args.seeds:
        for name in args.variants or VARIANTS:
            v = VARIANTS[name]
            jobs.append([sys.executable, __file__, "--train", args.train, "--val", args.val, "--test", args.test,
                         "--seed", str(seed), "--steps", str(args.steps), "--out", str(root / f"{name}__s{seed}"),
                         "--mode", v["mode"], "--depth", v["depth"], "--layers", str(v.get("layers", 1)),
                         "--d_model", str(args.d_model), "--frames", str(args.frames),
                         "--batch", str(args.batch), "--eval_every", str(args.eval_every),
                         *(["--checkpoint"] if args.checkpoint else [])])
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running: list[subprocess.Popen] = []
    for cmd in jobs:
        while len(running) >= args.jobs:
            running = [p for p in running if p.poll() is None]
            time.sleep(1)
        o = Path(cmd[cmd.index("--out") + 1])
        o.parent.mkdir(parents=True, exist_ok=True)
        running.append(subprocess.Popen(cmd, stdout=open(o.with_suffix(".log"), "a"), stderr=subprocess.STDOUT, env=env))
    for p in running:
        p.wait()
    print(f"-> {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--root", default="results/phase7_duplex_codec")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--mode", default="duplex", choices=["mono", "duplex", "listen"])
    ap.add_argument("--depth", default="std")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--tlayers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--ckpt_every", type=int, default=100, help="checkpoint interval (steps) with --checkpoint")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sweep(args) if args.sweep else run(args)


if __name__ == "__main__":
    main()
