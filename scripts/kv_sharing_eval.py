#!/usr/bin/env python
"""Zero-shot KV sharing across loops on trained duplex checkpoints (no retraining).

Loop t reads/writes cache slot ``t % k`` (Huginn-style); k = loops is the per-loop cache.
    python scripts/kv_sharing_eval.py results/phase7_duplex --samples 256
Writes ``kv_sharing.csv`` at the sweep root.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from looped_transformer.duplex.evaluate import metrics, run_streams
from looped_transformer.models import ModelConfig, build_model

import sys

sys.path.insert(0, str(Path(__file__).parent))
from duplex_eval import eval_sessions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--ns", default="8,16")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = Path(args.root)
    rows = []
    for ck in sorted(root.rglob("checkpoint.pt")):
        d = ck.parent
        res = json.loads((d / "result.json").read_text())
        mc = res["config"]["model"]
        if mc["arch"] != "looped" or mc.get("kv_source", "state") != "state":
            continue
        model = build_model(ModelConfig.from_dict(mc))
        model.load_state_dict(torch.load(ck, weights_only=False)["model"])
        model.eval()
        T = mc["num_loops"]
        for k in [None, *[s for s in (4, 2, 1) if s < T]]:
            for n in map(int, args.ns.split(",")):
                ss = eval_sessions(n, args.samples)
                preds, loops, _ = run_streams(model, ss, num_loops=T, kv_slots=k)
                m = metrics(ss, preds, loops)
                # KV memory per stream and per 1000 frames (per-loop caches: k = T)
                slots = T if k is None else k
                cache = model.new_cache(1, 1000)
                with torch.no_grad():
                    model.step(torch.zeros(1, 1000, dtype=torch.long), cache, kv_slots=k)
                rows.append(dict(run=d.name, kv_slots=slots, n=n, kv_mb_per_1k_frames=cache.nbytes() / 2**20,
                                 **{x: m[x] for x in ("response_exact", "frame_acc", "onset_on_time",
                                                       "barge_in_stop_rate", "bc_recall", "talk_over_rate")}))
                print(f"{d.name:36s} slots={slots:2d} n={n:2d} resp {m['response_exact']:.3f} "
                      f"KV {rows[-1]['kv_mb_per_1k_frames']:.2f} MB/1k frames", flush=True)
    with open(root / "kv_sharing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {root}/kv_sharing.csv")


if __name__ == "__main__":
    main()
