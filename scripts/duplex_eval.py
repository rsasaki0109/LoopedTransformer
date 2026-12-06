#!/usr/bin/env python
"""Free-running streaming evaluation of trained duplex models (KV cache, one frame/step).

    python scripts/duplex_eval.py results/phase7_duplex [--samples 256] [--threads 1]

For every run directory with checkpoint.pt whose task is ``duplex``, writes
``streaming.json`` next to ``result.json``:

* free-running metrics per eval difficulty n at the trained loop count
* looped models: metrics at other fixed loop counts, and with per-frame adaptive halting
  (mean loops per frame category: user speaking / turn end / system speaking / silence)
* per-frame latency of a single stream (batch 1) vs the 80 ms frame budget

and ``streaming.csv`` (one row per run x setting x n) at the sweep root.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from looped_transformer.duplex.evaluate import frame_latency, metrics, run_streams
from looped_transformer.duplex.task import generate_session
from looped_transformer.models import ModelConfig, build_model
from looped_transformer.training.evaluate import EVAL_SEED

FRAME_MS = 80.0  # Mimi-style 12.5 Hz frames


def eval_sessions(n: int, k: int):
    g = torch.Generator().manual_seed(EVAL_SEED + 7919 * n)  # same sessions for every model
    return [generate_session(n, g) for _ in range(k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--loops", default="1,2,4,8,12,16")
    ap.add_argument("--adaptive", default="confidence:0.9,confidence:0.99,output:0.01")
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    root = Path(args.root)
    rows = []
    for ck in sorted(root.rglob("checkpoint.pt")):
        d = ck.parent
        if args.filter not in d.name or not (d / "result.json").exists():
            continue
        res = json.loads((d / "result.json").read_text())
        cfg = res["config"]
        if cfg["task"]["name"] != "duplex":
            continue
        model = build_model(ModelConfig.from_dict(cfg["model"]))
        model.load_state_dict(torch.load(ck, weights_only=False)["model"])
        model.eval()
        looped = model.is_looped
        T_train = cfg["model"].get("num_loops") if looped else None
        settings: list[tuple[str, dict]] = [("trained", {"num_loops": T_train})]
        if looped:
            settings += [(f"loops{L}", {"num_loops": L}) for L in map(int, args.loops.split(","))
                         if L != T_train]
            for spec in args.adaptive.split(","):
                crit, thr = spec.split(":")
                settings.append((f"adaptive_{crit}{thr}", {"adaptive": {
                    "criterion": crit, "threshold": float(thr),
                    "max_loops": 2 * T_train}}))
        out = {"run": d.name, "settings": {}}
        for name, kw in settings:
            out["settings"][name] = {}
            for n in cfg["task"]["eval_ns"]:
                ss = eval_sessions(n, args.samples)
                preds, loops, _ = run_streams(model, ss, **kw)
                m = metrics(ss, preds, loops)
                out["settings"][name][str(n)] = m
                rows.append({"run": d.name, "setting": name, "n": n,
                             **{k: v for k, v in m.items() if not isinstance(v, dict)},
                             **{f"loops_{c}": v for c, v in m["mean_loops_by_category"].items()}})
            print(f"{d.name:40s} {name:22s} " + " ".join(
                f"n{n}:{out['settings'][name][str(n)]['response_exact']:.2f}"
                for n in cfg["task"]["eval_ns"]), flush=True)
        n_id = cfg["task"]["train_max_n"]
        sess = eval_sessions(n_id, 1)[0]
        lat = {"trained": frame_latency(model, sess, num_loops=T_train)}
        for name, kw in settings:
            if name.startswith("adaptive"):
                lat[name] = frame_latency(model, sess, **kw)
        for v in lat.values():
            v["real_time_factor"] = v["frame_ms_p99"] / FRAME_MS
        out["latency_bs1"] = lat
        out["threads"] = args.threads
        (d / "streaming.json").write_text(json.dumps(out, indent=1))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(root / "streaming.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"-> {root}/streaming.csv")


if __name__ == "__main__":
    main()
