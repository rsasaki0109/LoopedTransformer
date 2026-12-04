#!/usr/bin/env python
"""Collect result.json files (from any number of machines) into CSV tables + plots.

    python scripts/aggregate.py results/phase1_main

Writes, inside the sweep directory:
    runs.csv       one row per run (all machines, all seeds)
    summary.csv    mean / std / n over seeds, per (task, model)
    summary.md     markdown table for the docs
    plots/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

# Categorical slots in fixed order (reference palette, light mode); colour follows the model.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.rglob("result.json")):
        r = json.loads(p.read_text())
        task, model, seed = r["name"].split("__")
        m = r["metrics"]
        row = {
            "group": r["group"], "task": task, "model": model, "seed": int(seed[1:]),
            "machine": r["env"]["machine_id"], "cpu_model": r["env"]["cpu_model"],
            "threads": r["threads"], "torch": r["env"]["torch"],
        }
        for k, v in m.items():
            if k == "inference":
                for bs, d in v.items():
                    row[f"latency_ms_bs{bs}"] = d["latency_ms_median"]
                    row[f"infer_tokens_per_s_bs{bs}"] = d["tokens_per_s"]
            elif not isinstance(v, (dict, list)):
                row[k] = v
        for n, d in r["eval_by_n"].items():
            row[f"seq_acc_n{n}"] = d["seq_acc"]
            row[f"token_acc_n{n}"] = d["token_acc"]
        for L, byn in r.get("eval_by_loops", {}).items():
            for n, d in byn.items():
                row[f"seq_acc_L{L}_n{n}"] = d["seq_acc"]
        for a in r.get("adaptive", []):
            key = f"adaptive_{a['criterion']}_{a.get('threshold')}_n{a['n']}"
            row[key + "_acc"] = a["seq_acc"]
            row[key + "_loops"] = a["mean_loops"]
        row["_eval_ns"] = list(r["eval_by_n"].keys())
        row["_train_max_n"] = r["config"]["task"]["train_max_n"]
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys and not k.startswith("_")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["model"])].append(r)
    out = []
    for (task, model), rs in sorted(groups.items()):
        s: dict = {"task": task, "model": model, "n_seeds": len(rs)}
        numeric = [k for k, v in rs[0].items() if isinstance(v, (int, float)) and k not in {"seed", "threads"}]
        for k in numeric:
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and not math.isnan(r[k])]
            if not vals:
                continue
            s[k] = statistics.fmean(vals)
            s[k + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        s["_eval_ns"] = rs[0]["_eval_ns"]
        s["_train_max_n"] = rs[0]["_train_max_n"]
        out.append(s)
    return out


def model_order(models: list[str]) -> list[str]:
    seen: list[str] = []
    for m in models:
        if m not in seen:
            seen.append(m)
    return seen


def markdown(summary: list[dict], models: list[str]) -> str:
    lines = []
    tasks = model_order([s["task"] for s in summary])
    for task in tasks:
        ss = [s for s in summary if s["task"] == task]
        ns = ss[0]["_eval_ns"]
        tm = ss[0]["_train_max_n"]
        lines.append(f"\n#### {task}  (trained n <= {tm})\n")
        hdr = ["model", "params", "train s", *[f"acc n={n}" + (" (ID)" if int(n) == tm else "") for n in ns],
               "val loss", "lat ms (bs1)", "peak RSS MB"]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        for m in models:
            s = next((x for x in ss if x["model"] == m), None)
            if s is None:
                continue
            accs = [f"{s.get(f'seq_acc_n{n}', float('nan')):.3f} ± {s.get(f'seq_acc_n{n}_std', 0):.3f}" for n in ns]
            lines.append("| " + " | ".join([
                m, f"{s['param_count'] / 1e3:.0f}K", f"{s['train_time_s']:.0f}", *accs,
                f"{s['val_loss']:.3f}", f"{s.get('latency_ms_bs1', float('nan')):.2f}",
                f"{s['peak_rss_train_mb']:.0f}",
            ]) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- plots
def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.set_ylabel(ylabel, fontsize=8, color=TEXT2)
    ax.tick_params(labelsize=7, colors=TEXT2, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)


# Chance level of exact-match accuracy for single-answer tasks (uniform guessing).
CHANCE = {"parity": 0.5, "graph_reachability": 0.5, "pointer_chasing": 1 / 16,
          "associative_recall": 0.1}


def plot_length_generalisation(summary, models, out: Path, runs: list[dict] | None = None) -> None:
    """Mean over seeds as a line; every individual seed as a small marker (seed results
    are often bimodal, where a mean +/- std bar would be misleading)."""
    import matplotlib.pyplot as plt

    tasks = model_order([s["task"] for s in summary])
    cols = 4
    rows_n = math.ceil(len(tasks) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 2.6 * rows_n), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        ss = [s for s in summary if s["task"] == task]
        ns = [int(n) for n in ss[0]["_eval_ns"]]
        for i, m in enumerate(models):
            s = next((x for x in ss if x["model"] == m), None)
            if s is None:
                continue
            y = [s.get(f"seq_acc_n{n}", float("nan")) for n in ns]
            ax.plot(ns, y, color=PALETTE[i], marker=MARKERS[i], markersize=4, linewidth=2,
                    label=f"{m} (mean, n={s['n_seeds']} seeds)")
            for r in runs or []:
                if r["task"] == task and r["model"] == m:
                    ax.scatter(ns, [r.get(f"seq_acc_n{n}", float("nan")) for n in ns], s=10,
                               color=PALETTE[i], marker=MARKERS[i], alpha=0.45, linewidths=0)
        ax.axvline(ss[0]["_train_max_n"], color=TEXT2, linewidth=1, linestyle=":")
        if task in CHANCE:
            ax.axhline(CHANCE[task], color=TEXT2, linewidth=1, linestyle="--")
            ax.text(ns[-1], CHANCE[task] + 0.02, "chance", fontsize=6, color=TEXT2, ha="right")
        ax.set_ylim(-0.03, 1.03)
        _style(ax, task, "difficulty n (dotted = max train n)", "exact-match acc")
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    fig.suptitle("Exact-match accuracy vs difficulty. Lines: seed mean; faint markers: individual seeds",
                 fontsize=9, color=TEXT2, x=0.01, ha="left")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", fontsize=8, frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_loop_sweep(runs_summary, models, out: Path, runs: list[dict] | None = None) -> None:
    """Accuracy at the largest training difficulty vs *test-time* loop count.

    Line = seed mean, faint markers = individual seeds, ringed marker = the loop count the
    model was trained with (``default_loops``)."""
    import matplotlib.pyplot as plt

    looped = [m for m in models if any(k.startswith("seq_acc_L") for s in runs_summary
                                       if s["model"] == m for k in s)]
    if not looped:
        return
    tasks = [t for t in model_order([s["task"] for s in runs_summary])
             if any(s["task"] == t and s["model"] in looped for s in runs_summary)]
    cols = min(4, len(tasks))
    rows_n = math.ceil(len(tasks) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.6 * cols + 1.8, 2.8 * rows_n), squeeze=False)
    handles = {}
    for ax, task in zip(axes.flat, tasks):
        ss = [s for s in runs_summary if s["task"] == task]
        n = ss[0]["_train_max_n"]
        for m in looped:
            s = next((x for x in ss if x["model"] == m), None)
            if s is None:
                continue
            i = models.index(m)
            Ls = sorted({int(k.split("_")[2][1:]) for k in s
                         if k.startswith("seq_acc_L") and not k.endswith("_std")})
            y = [s.get(f"seq_acc_L{L}_n{n}", float("nan")) for L in Ls]
            (h,) = ax.plot(Ls, y, color=PALETTE[i], marker=MARKERS[i], markersize=4, linewidth=2)
            handles[m] = h
            for r in runs or []:
                if r["task"] == task and r["model"] == m:
                    ax.scatter(Ls, [r.get(f"seq_acc_L{L}_n{n}", float("nan")) for L in Ls], s=10,
                               color=PALETTE[i], marker=MARKERS[i], alpha=0.45, linewidths=0)
            T = s.get("default_loops")
            if T and not math.isnan(T) and int(T) in Ls:
                ax.scatter([T], [y[Ls.index(int(T))]], s=90, facecolors="none",
                           edgecolors=PALETTE[i], linewidths=1.5, zorder=5)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.03, 1.03)
        _style(ax, f"{task}  (n = {n}, largest training n)", "test-time loops", "exact-match acc")
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    fig.legend(list(handles.values()), list(handles), loc="center right", fontsize=8, frameon=False)
    fig.suptitle("Accuracy vs test-time loops. Ring: loops used in training; "
                 "faint markers: individual seeds", fontsize=9, color=TEXT2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1 - 1.8 / (3.6 * cols + 1.8), 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_costs(summary, models, out: Path) -> None:
    import matplotlib.pyplot as plt

    metrics = [("param_count", "parameters"), ("train_time_s", "train time [s]"),
               ("latency_ms_bs1", "latency bs=1 [ms]"), ("peak_rss_train_mb", "peak RSS train [MB]")]
    tasks = model_order([s["task"] for s in summary])
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 2.6))
    for ax, (k, lab) in zip(axes, metrics):
        for i, m in enumerate(models):
            vals = [next((s.get(k, float("nan")) for s in summary if s["task"] == t and s["model"] == m), float("nan")) for t in tasks]
            vals = [v for v in vals if not math.isnan(v)]
            if not vals:
                continue
            ax.bar(i, statistics.fmean(vals), color=PALETTE[i], width=0.7)
            ax.text(i, statistics.fmean(vals), f"{statistics.fmean(vals):.3g}", ha="center",
                    va="bottom", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=7, rotation=20)
        _style(ax, lab + " (mean over tasks)", "", "")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--models", default="", help="comma-separated display order")
    args = ap.parse_args()
    root = Path(args.sweep_dir)
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"no result.json under {root}")
    models = args.models.split(",") if args.models else model_order([r["model"] for r in runs])
    summary = summarise(runs)
    write_csv(root / "runs.csv", runs)
    write_csv(root / "summary.csv", summary)
    machines = sorted({(r["machine"], r["cpu_model"], r["torch"]) for r in runs})
    hdr = "Machines: " + "; ".join(f"`{m}` {c} (torch {t})" for m, c, t in machines) + "\n"
    (root / "summary.md").write_text(hdr + markdown(summary, models))
    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib not installed: skipping plots")
        return
    (root / "plots").mkdir(exist_ok=True)
    plot_length_generalisation(summary, models, root / "plots" / "length_generalisation.png", runs)
    plot_loop_sweep(summary, models, root / "plots" / "test_time_loops.png", runs)
    plot_costs(summary, models, root / "plots" / "costs.png")
    print(f"{len(runs)} runs -> {root}/summary.md, plots/")


if __name__ == "__main__":
    main()
