#!/usr/bin/env python
"""Run one experiment.

    python scripts/train.py --config configs/tasks/parity.yaml \
        --set model.arch=looped model.num_loops=8 seed=1 --out results/runs/demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from looped_transformer.training import ExperimentConfig, load_yaml, parse_overrides, run_experiment
from looped_transformer.training.config import deep_update


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. model.d_model=256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    d = deep_update(load_yaml(args.config), parse_overrides(args.set))
    cfg = ExperimentConfig.from_dict(d)
    res = run_experiment(cfg, Path(args.out), resume=not args.no_resume)
    m = res["metrics"]
    print(json.dumps({k: m[k] for k in (
        "param_count", "train_time_s", "val_loss", "val_seq_acc", "peak_rss_train_mb",
        "flops_per_forward_measured")}, indent=1))


if __name__ == "__main__":
    main()
