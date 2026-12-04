#!/usr/bin/env python
"""Run a sweep of experiments, each in its own subprocess (clean peak-RSS measurement).

Sweep YAML::

    name: phase1_main
    tasks: [configs/tasks/parity.yaml, ...]      # paths relative to repo root
    models:                                      # named override sets
      std_L8: {model: {arch: standard, n_layers: 8}}
      loop_1x8: {model: {arch: looped, num_loops: 8}}
    task_overrides: {addition: {task: {positions: segment}}}   # optional, per task name
    common: {train: {steps: 1500}}               # applied to every run
    seeds: [0, 1]

Output: ``results/<sweep>/<machine_id>/<task>__<model>__s<seed>/result.json``.
Runs whose result.json exists are skipped, so a sweep can be resumed after a crash,
and ``--shard i/N`` splits it across N independent machines (e.g. several CPU clouds).
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from looped_transformer.training.config import deep_update, load_yaml
from looped_transformer.utils.env import machine_id

ROOT = Path(__file__).resolve().parents[1]


def plan(sweep: dict) -> list[tuple[str, dict]]:
    runs = []
    for task_path, (mname, mover), seed in itertools.product(
        sweep["tasks"], sweep["models"].items(), sweep.get("seeds", [0])
    ):
        base = load_yaml(ROOT / task_path)
        tname = base["task"]["name"]
        cfg = deep_update(base, sweep.get("common", {}))
        cfg = deep_update(cfg, sweep.get("task_overrides", {}).get(tname, {}))
        cfg = deep_update(cfg, mover or {})
        cfg = deep_update(cfg, sweep.get("task_model_overrides", {}).get(f"{tname}/{mname}", {}))
        cfg["seed"] = seed
        cfg["name"] = f"{tname}__{mname}__s{seed}"
        cfg["group"] = sweep["name"]
        runs.append((cfg["name"], cfg))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default="0/1", help="i/N: run every N-th run starting at i")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--machine", default=os.environ.get("LT_MACHINE_ID") or machine_id())
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--filter", default="", help="only run names containing this substring")
    args = ap.parse_args()

    with open(args.sweep) as f:
        sweep = yaml.safe_load(f)
    runs = [r for r in plan(sweep) if args.filter in r[0]]
    i, n = map(int, args.shard.split("/"))
    runs = runs[i::n]
    out_root = Path(args.results) / sweep["name"] / args.machine
    todo = [(name, cfg) for name, cfg in runs if not (out_root / name / "result.json").exists()]
    print(f"{len(runs)} runs in shard, {len(todo)} to do -> {out_root}")
    if args.dry_run:
        for name, _ in todo:
            print("  ", name)
        return

    env = {**os.environ, "LT_MACHINE_ID": args.machine, "OMP_NUM_THREADS": "1"}

    def one(item: tuple[str, dict]) -> tuple[str, int, float]:
        name, cfg = item
        final = out_root / name
        # Work in a git-ignored "<name>.partial" dir; rename only once the run succeeded,
        # so unfinished runs never appear as results. A crashed run resumes from its
        # checkpoint in the .partial dir on the next invocation.
        d = out_root / f"{name}.partial"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        threads = str(cfg.get("threads") or 1)
        t0 = time.time()
        with open(d / "stdout.log", "w") as log:
            rc = subprocess.call(
                [sys.executable, str(ROOT / "scripts/train.py"), "--config", str(d / "config.yaml"),
                 "--out", str(d)],
                stdout=log, stderr=subprocess.STDOUT,
                env={**env, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads},
            )
        if rc == 0 and (d / "result.json").exists():
            if final.exists():
                import shutil

                shutil.rmtree(final)
            d.rename(final)
        return name, rc, time.time() - t0

    with ThreadPoolExecutor(args.jobs) as ex:
        for name, rc, dt in ex.map(one, todo):
            print(f"[{'ok' if rc == 0 else 'FAIL'}] {name} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
