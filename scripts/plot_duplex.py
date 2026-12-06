#!/usr/bin/env python
"""Plots for Phase 7: free-running duplex metrics and streaming latency.

    python scripts/plot_duplex.py results/phase7_duplex results/stream_latency/<machine>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from aggregate import MARKERS, PALETTE, TEXT2, _style  # noqa: E402

MODELS = ["std_L1", "std_L4", "std_L8", "loop_1x4", "loop_1x8", "loop_1x8_sin",
          "loop_1x8_rand", "loop_1x8_sin_rand"]
CATS = ["user_speaking", "turn_end", "system_speaking", "silence"]


def main() -> None:
    sweep, lat_dir = Path(sys.argv[1]), Path(sys.argv[2])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_csv(sweep / "streaming.csv")
    d["model"] = d.run.str.split("__").str[1]
    (sweep / "plots").mkdir(exist_ok=True)

    # 1) free-running response accuracy vs n (trained loop count), per-seed markers
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    t = d[d.setting == "trained"]
    for i, m in enumerate(MODELS):
        s = t[t.model == m]
        if s.empty:
            continue
        mean = s.groupby("n").response_exact.mean()
        ls = "--" if m.startswith("std") else "-"
        axes[0].plot(mean.index, mean.values, color=PALETTE[i], marker=MARKERS[i], linestyle=ls,
                     linewidth=2, markersize=4, label=m)
        axes[0].scatter(s.n, s.response_exact, color=PALETTE[i], marker=MARKERS[i], s=10, alpha=0.45,
                        linewidths=0)
    axes[0].axvline(8, color=TEXT2, linewidth=1, linestyle=":")
    axes[0].set_ylim(-0.03, 1.03)
    _style(axes[0], "free-running response exact match", "max utterance length n (dotted: train max)",
           "response exact")
    axes[0].legend(fontsize=6, frameon=False, ncol=2)

    # 2) test-time loops (fixed) at n=8
    for i, m in enumerate(MODELS):
        if not m.startswith("loop"):
            continue
        s = d[(d.model == m) & (d.n == 8) & ~d.setting.str.startswith("adaptive")].copy()
        T = 4 if m == "loop_1x4" else 8
        s["L"] = [T if x == "trained" else int(x[5:]) for x in s.setting]
        g = s.groupby("L").response_exact.mean().sort_index()
        axes[1].plot(g.index, g.values, color=PALETTE[i], marker=MARKERS[i], linewidth=2,
                     markersize=4, label=m)
        axes[1].scatter([T], [g[T]], s=90, facecolors="none", edgecolors=PALETTE[i], linewidths=1.5)
    axes[1].set_xscale("log", base=2)
    axes[1].set_ylim(-0.03, 1.03)
    _style(axes[1], "n=8: fixed test-time loops (ring: trained)", "loops per frame", "response exact")
    axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(sweep / "plots" / "duplex_free_running.png", dpi=140)
    plt.close(fig)

    # 3) adaptive: loops spent per frame category (n=8, mean over seeds)
    a = d[d.setting.str.startswith("adaptive") & (d.n == 8)]
    a = a.groupby(["model", "setting"])[[f"loops_{c}" for c in CATS] + ["response_exact"]].mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels, x = [], 0
    for (m, st), row in a.iterrows():
        for j, c in enumerate(CATS):
            ax.bar(x + j * 0.2, row[f"loops_{c}"], width=0.18, color=PALETTE[j],
                   label=c if x == 0 else None)
        crit = st.replace("adaptive_", "").replace("confidence", "conf ").replace("output", "KL ")
        labels.append((x + 0.3, f"{m.replace('loop_', '')} {crit} (acc {row.response_exact:.2f})"))
        x += 1
    ax.set_xticks([p for p, _ in labels])
    ax.set_xticklabels([s for _, s in labels], fontsize=6, rotation=35, ha="right")
    _style(ax, "adaptive halting: mean loops per frame type (n=8)", "", "loops")
    ax.legend(fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(sweep / "plots" / "duplex_adaptive_loops.png", dpi=140)
    plt.close(fig)

    # 4) per-frame latency (random weights, batch 1)
    sl = pd.read_csv(lat_dir / "stream_latency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, th in zip(axes, sorted(sl.threads.unique())):
        for i, arch in enumerate(["std_L8", "loop_1x8"]):
            for k, prec in enumerate(["fp32", "bf16"]):
                s = sl[(sl.arch == arch) & (sl.threads == th) & (sl.precision == prec)
                       & (sl.context == sl.context.max())].sort_values("d_model")
                ax.plot(s.d_model, s.frame_ms_median, color=PALETTE[i], marker=MARKERS[i],
                        linestyle=["-", "--"][k], linewidth=2, markersize=4, label=f"{arch} {prec}")
        ax.axhline(80, color=TEXT2, linewidth=1, linestyle=":")
        ax.text(sl.d_model.min(), 82, "80 ms frame", fontsize=6, color=TEXT2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _style(ax, f"per-frame decode, {th} thread(s), {sl.context.max()} cached frames",
               "d_model", "median ms / frame")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(lat_dir / "stream_latency.png", dpi=140)
    plt.close(fig)
    print("plots written")


if __name__ == "__main__":
    main()
