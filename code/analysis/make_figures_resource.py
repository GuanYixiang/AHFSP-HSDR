# -*- coding: utf-8 -*-
"""Resource-side figures.  Run analyze_resource.py first."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
T = os.path.join(ROOT, "data", "tables")
FIG = os.path.join(ROOT, "figures")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.5, "axes.linewidth": 0.7,
    "grid.linewidth": 0.4, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
})
d = pd.read_csv(os.path.join(T, "resource_master_dedup.csv"))


# ------------------------------------------------------------ FR1 capacity vs batch size
def fr1():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for gate, suf, col, mk in (("official gate (thresh)", "_thr", "#2980b9", "o"),
                               ("retrieve-first", "_r", "#c0392b", "^")):
        ax.scatter(d["N"], d["store_peak" + suf] + 1, s=6, c=col, marker=mk, alpha=0.55,
                   linewidths=0, label=gate)
    n = np.array([35, 1300])
    ax.plot(n, n, "k--", lw=0.6, label="$y=N$ (warehouse)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("batch size $N$ (pieces)")
    ax.set_ylabel("AS/RS peak occupancy (units)")
    ax.set_title("(a) capacity the AS/RS would need")
    ax.grid(ls=":", lw=0.4, which="both")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    bins = [(35, 60), (61, 100), (101, 200), (201, 400), (401, 700), (701, 1300)]
    lab = ["35-60", "61-100", "101-200", "201-400", "401-700", "701-1300"]
    x = np.arange(len(bins)); w = 0.36
    for i, (gate, suf, col) in enumerate((("thresh", "_thr", "#2980b9"), ("retr", "_r", "#c0392b"))):
        v = [100.0 * (d[(d["N"] >= lo) & (d["N"] <= hi)]["store_peak" + suf]
                      / d[(d["N"] >= lo) & (d["N"] <= hi)]["N"]).median() for lo, hi in bins]
        ax.bar(x + (i - 0.5) * w, v, width=w, color=col, edgecolor="k", linewidth=0.3,
               label="official" if i == 0 else "retrieve-first")
        for xi, vi in zip(x + (i - 0.5) * w, v):
            ax.text(xi, vi + 1.5, "%.0f" % vi, ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=6.3)
    ax.set_ylabel("peak / $N$  [%]"); ax.set_ylim(0, 112)
    ax.set_xlabel("$N$ bin")
    ax.set_title("(b) capacity per piece")
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(os.path.join(FIG, "FR1_capacity.png"))
    plt.close(fig)


# ------------------------------------------------------------ FR2 S1 main effects
def fr2():
    cm = pd.read_csv(os.path.join(T, "R2_effects_cmax_thr.csv"))
    cmr = pd.read_csv(os.path.join(T, "R2_effects_cmax_r.csv"))
    pk = pd.read_csv(os.path.join(T, "R2_effects_store_peak_thr.csv"))
    pkr = pd.read_csv(os.path.join(T, "R2_effects_store_peak_r.csv"))
    keys = ["m=4", "K=2", "kappa=2", "B=4", "B=12", "nf=2", "n=20", "k=8"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, (a, b, title) in zip(axes, [(cm, cmr, "(a) $C_{max}$"), (pk, pkr, "(b) AS/RS peak")]):
        va = a.set_index("factor")["effect_pct"].reindex(keys)
        vb = b.set_index("factor")["effect_pct"].reindex(keys)
        y = np.arange(len(keys)); h = 0.36
        ax.barh(y - h / 2, va, height=h, color="#2980b9", edgecolor="k", linewidth=0.3, label="official gate")
        ax.barh(y + h / 2, vb, height=h, color="#c0392b", edgecolor="k", linewidth=0.3, label="retrieve-first")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y); ax.set_yticklabels(keys)
        ax.set_xlabel("effect on the response [%]")
        ax.set_title(title)
        ax.grid(axis="x", ls=":", lw=0.4)
    axes[0].invert_yaxis()
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.legend(h1, l1, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.savefig(os.path.join(FIG, "FR2_effects.png"))
    plt.close(fig)


# ------------------------------------------------------------ FR3 bottleneck
def fr3():
    r3 = pd.read_csv(os.path.join(T, "R3_bottleneck.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3),
                             gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.32})
    ax = axes[0]
    x = np.arange(len(r3))
    ax.bar(x, r3["share_pct"], color=["#7f8c8d", "#95a5a6", "#bdc3c7"][:len(r3)], edgecolor="k", linewidth=0.4)
    for xi, v in zip(x, r3["share_pct"]):
        ax.text(xi, v + 1.5, "%.0f%%" % v, ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(r3["bottleneck"], fontsize=6.5)
    ax.set_ylabel("% of instances")
    ax.set_ylim(0, 72)
    ax.set_title("(a) which resource binds (argmax utilisation)")
    ax.grid(axis="y", ls=":", lw=0.4)
    ax = axes[1]
    ax.bar(x, r3["gate_gain_pct"], color="#c0392b", edgecolor="k", linewidth=0.4, width=0.55)
    for xi, v in zip(x, r3["gate_gain_pct"]):
        ax.text(xi, v + 0.3, "%.1f" % v, ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(r3["bottleneck"], fontsize=6.5)
    ax.set_ylabel("gate gain [%]")
    ax.set_ylim(0, 18)
    ax.set_title("(b) gain of retrieve-first, same split")
    ax.grid(axis="y", ls=":", lw=0.4)
    fig.savefig(os.path.join(FIG, "FR3_bottleneck.png"))
    plt.close(fig)


if __name__ == "__main__":
    fr1(); print("FR1 ok")
    fr2(); print("FR2 ok")
    fr3(); print("FR3 ok")
