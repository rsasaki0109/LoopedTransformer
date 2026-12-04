#!/usr/bin/env python
"""Plots + markdown tables for benchmarks/cpu_inference.py output.

    python scripts/plot_inference.py results/cpu_inference/<machine_id>

Writes ``inference_summary.md`` and ``plots/{scale,threads,precision}.png`` next to the CSV.
Same-FLOPs pair: std_L8 (8 distinct layers) vs loop_1x8 (1 layer applied 8 times).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from aggregate import MARKERS, PALETTE, TEXT2, _style  # noqa: E402

ARCH_ORDER = ["std_L8", "loop_1x8"]


def to_md(df: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    df = df.reset_index()
    cols = [" ".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    args = ap.parse_args()
    root = Path(args.dir)
    df = pd.read_csv(root / "inference.csv")
    (root / "plots").mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    md = [f"CPU inference benchmark (`{root.name}`), median latency of {int(df.reps.iloc[0])} reps\n"]
    key = ["d_model", "seq_len", "threads", "batch", "precision"]

    # ---- scale: latency vs d, per seq len; ratio loop/std
    sc = df[df.suite == "scale"]
    if len(sc):
        p = sc.pivot_table(index=["d_model", "seq_len"], columns="arch", values="latency_ms_median")
        p["loop/std"] = p["loop_1x8"] / p["std_L8"]
        w = sc[sc.arch == "std_L8"].set_index(["d_model", "seq_len"])["weight_mb_fp32"]
        p["std_L8 weights MB"] = w
        md += ["### Size x sequence length (4 threads, batch 1, fp32)\n", to_md(p), "\n"]
        seqs = sorted(sc.seq_len.unique())
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0))
        for j, a in enumerate(ARCH_ORDER):
            for k, L in enumerate(seqs):
                s = sc[(sc.arch == a) & (sc.seq_len == L)].sort_values("d_model")
                axes[0].plot(s.d_model, s.latency_ms_median, color=PALETTE[j], marker=MARKERS[j],
                             linestyle=["-", "--", ":"][k % 3], linewidth=2, markersize=4,
                             label=f"{a} L={L}")
        axes[0].set_xscale("log", base=2)
        axes[0].set_yscale("log")
        _style(axes[0], "latency vs width", "d_model", "median latency [ms]")
        axes[0].legend(fontsize=6, frameon=False)
        for k, L in enumerate(seqs):
            r = p.xs(L, level="seq_len")
            axes[1].plot(r.index, r["loop/std"], color=PALETTE[2 + k], marker=MARKERS[2 + k],
                         linewidth=2, markersize=4, label=f"L={L}")
        axes[1].axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
        axes[1].set_xscale("log", base=2)
        _style(axes[1], "loop_1x8 / std_L8 latency (same FLOPs)", "d_model", "ratio (<1: looped faster)")
        axes[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(root / "plots" / "scale.png", dpi=140)
        plt.close(fig)

    # ---- threads: speedup vs threads
    th = df[df.suite == "threads"]
    if len(th):
        base = th[th.threads == 1].set_index(["arch", "d_model", "batch"])["latency_ms_median"]
        th = th.assign(speedup=[base[(a, d, b)] / l for a, d, b, l in
                                zip(th.arch, th.d_model, th.batch, th.latency_ms_median)])
        p = th.pivot_table(index=["d_model", "batch", "threads"], columns="arch",
                           values=["latency_ms_median", "speedup"])
        md += ["### Thread scaling (seq 128, fp32)\n", to_md(p), "\n"]
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        for j, a in enumerate(ARCH_ORDER):
            for k, (d, b) in enumerate(sorted({(d, b) for d, b in zip(th.d_model, th.batch)})):
                s = th[(th.arch == a) & (th.d_model == d) & (th.batch == b)].sort_values("threads")
                ax.plot(s.threads, s.speedup, color=PALETTE[j], marker=MARKERS[j],
                        linestyle=["-", "--", ":", "-."][k % 4], linewidth=2, markersize=4,
                        label=f"{a} d={d} bs={b}")
        ts = sorted(th.threads.unique())
        ax.plot(ts, ts, color=TEXT2, linewidth=1, linestyle="--")
        _style(ax, "thread speedup (dashed grey: linear)", "threads", "speedup vs 1 thread")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(root / "plots" / "threads.png", dpi=140)
        plt.close(fig)

    # ---- precision: speedup vs fp32
    pr = df[df.suite == "precision"]
    if len(pr):
        base = pr[pr.precision == "fp32"].set_index(["arch", "d_model", "threads", "batch"])["latency_ms_median"]
        pr = pr.assign(speedup=[base[(a, d, t, b)] / l for a, d, t, b, l in
                                zip(pr.arch, pr.d_model, pr.threads, pr.batch, pr.latency_ms_median)])
        p = pr.pivot_table(index=["arch", "d_model", "threads", "batch"], columns="precision",
                           values="speedup")
        md += ["### Precision: speedup over fp32 (seq 128)\n", to_md(p), "\n"]
        p2 = pr.pivot_table(index=["arch", "d_model", "threads", "batch"], columns="precision",
                            values="latency_ms_median")
        md += ["### Precision: median latency [ms]\n", to_md(p2), "\n"]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
        for ax, prec in zip(axes, ["bf16", "int8"]):
            for j, a in enumerate(ARCH_ORDER):
                for k, (t, b) in enumerate(sorted({(t, b) for t, b in zip(pr.threads, pr.batch)})):
                    s = pr[(pr.arch == a) & (pr.precision == prec) & (pr.threads == t)
                           & (pr.batch == b)].sort_values("d_model")
                    ax.plot(s.d_model, s.speedup, color=PALETTE[j], marker=MARKERS[j],
                            linestyle=["-", "--", ":", "-."][k % 4], linewidth=2, markersize=4,
                            label=f"{a} th={t} bs={b}")
            ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
            ax.set_xscale("log", base=2)
            _style(ax, f"{prec} speedup over fp32", "d_model", "speedup (>1: faster)")
        axes[0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(root / "plots" / "precision.png", dpi=140)
        plt.close(fig)

    (root / "inference_summary.md").write_text("\n".join(md))
    print(f"-> {root}/inference_summary.md, plots/")


if __name__ == "__main__":
    main()
