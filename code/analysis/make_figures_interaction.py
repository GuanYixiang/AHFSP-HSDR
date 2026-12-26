# -*- coding: utf-8 -*-
"""F11/F12: how each method behaves under each instance condition.

Reads tables/T14_gain_by_condition.csv and tables/T15_variance_explained.csv
(run analyze_interaction.py first) and figures/F11_condition_heatmap.png,
figures/F12_lever_sensitivity.png.
"""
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
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.7, "figure.dpi": 300,
    "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
})

METHODS = ["V0", "OSRA", "SA", "MWKR+retr", "V5u", "SA+retr"]
LAB = {"V0": "V0 (6 rules, official gate)", "OSRA": "OSRA (446 sims)",
       "SA": "SA (official gate)", "MWKR+retr": "MWKR+retr (1 DES)",
       "V5u": "V5u (6 DES)", "SA+retr": "SA+retr"}
t14 = pd.read_csv(os.path.join(T, "T14_gain_by_condition.csv"))


def panel(ax, fac, levels, title, vmin=0, vmax=20):
    sub = t14[t14["factor"] == fac]
    M = np.full((len(METHODS), len(levels)), np.nan)
    for i, me in enumerate(METHODS):
        for j, lv in enumerate(levels):
            r = sub[(sub["method"] == me) & (sub["level"] == lv)]
            if len(r):
                M[i, j] = r.iloc[0]["mean_%"]
    im = ax.imshow(M, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(METHODS)):
        for j in range(len(levels)):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(j, i, "%.1f" % v, ha="center", va="center", fontsize=5.8,
                        color="white" if v > vmax * 0.6 else "#2c3e50")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, fontsize=7)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([LAB[m] for m in METHODS], fontsize=6.2)
    ax.set_title(title, fontsize=8)
    return im


def fig_heat():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.9),
                             gridspec_kw={"width_ratios": [1.5, 1], "hspace": 0.55, "wspace": 0.9})
    panel(axes[0, 0], "m", ["1", "2", "3", "4"], "(a) by pre-assembly lines $m$")
    panel(axes[0, 1], "K", ["1", "2"], "(b) by AGVs $K$")
    panel(axes[1, 0], "kappa", ["0", "1", "2"], "(c) by station slots $\\kappa$")
    panel(axes[1, 1], "Bbin", ["B=1", "B=2", "B=3-4", "B=5-8", "B>8"], "(d) by buffer $B$")
    cax = fig.add_axes([0.92, 0.12, 0.012, 0.76])
    im = axes[0, 0].images[0]
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean improvement over MWKR [%]", fontsize=7)
    fig.savefig(os.path.join(FIG, "F11_condition_heatmap.png"))
    plt.close(fig)
    print("F11 ok")


def fig_lever():
    t15 = pd.read_csv(os.path.join(T, "T15_variance_explained.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6),
                             gridspec_kw={"width_ratios": [1.45, 1.0, 1.0], "wspace": 0.55})
    # (a) eta^2 heatmap
    ax = axes[0]
    cols = [("m", "eta2_m"), ("K", "eta2_K"), ("$\\kappa$", "eta2_kappa"),
            ("B", "eta2_Bbin"), ("N", "eta2_logN")]
    M = t15[[c for _, c in cols]].to_numpy(float)
    im = ax.imshow(M, cmap="OrRd", vmin=0, vmax=0.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=5.8,
                    color="white" if M[i, j] > 0.36 else "#2c3e50")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c for c, _ in cols], fontsize=7)
    ax.set_yticks(range(len(t15)))
    ax.set_yticklabels(t15["lever"], fontsize=6.2)
    ax.set_title("(a) share of a lever's variance\nexplained by each factor ($\\eta^2$)", fontsize=7.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    # (b) who is strictly best, by K
    ax = axes[1]
    t19 = pd.read_csv(os.path.join(T, "T19_niche.csv")).set_index("method")
    x = np.arange(2)
    w = 0.34
    vals = [("V5u (6 DES)", "V5u", "#c0392b"), ("SA+retr", "SA+retr", "#16a085")]
    for i, (lab, key, col) in enumerate(vals):
        v = [t19.loc[key, "K=1"], t19.loc[key, "K=2"]]
        ax.bar(x + (i - 0.5) * w, v, width=w, label=lab, color=col, edgecolor="k", linewidth=0.3)
        for xi, vv in zip(x + (i - 0.5) * w, v):
            ax.text(xi, vv + 1.0, "%.0f" % vv, ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["K=1", "K=2"], fontsize=7.5)
    ax.set_xlabel("AGVs", fontsize=7.5)
    ax.set_ylabel("% of instances where strictly best", fontsize=6.8)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    ax.set_title("(b) the best method flips with $K$", fontsize=7.6)
    # (c) negative-rate map
    ax = axes[2]
    m = pd.read_csv(os.path.join(T, "master_1560.csv"))
    m["Bbin"] = pd.cut(m["B"], [0, 1, 2, 4, 10 ** 6],
                       labels=["1", "2", "3-4", ">=5"])
    neg = (m["ref"] - m["V5u"]) / m["ref"] * 100
    m["neg"] = neg < -1e-9
    bl = ["1", "2", "3-4", ">=5"]
    grid = np.full((4, len(bl)), np.nan)
    cnt = np.zeros((4, len(bl)), int)
    for i, mm in enumerate([1, 2, 3, 4]):
        for j, bb in enumerate(bl):
            d = m[(m["m"] == mm) & (m["Bbin"].astype(str) == bb)]
            cnt[i, j] = len(d)
            if len(d):
                grid[i, j] = d["neg"].mean() * 100
    im = ax.imshow(grid, cmap="Reds", vmin=0, vmax=25, aspect="auto")
    for i in range(4):
        for j in range(len(bl)):
            if cnt[i, j] == 0:
                ax.text(j, i, "–", ha="center", va="center", fontsize=6, color="#bdc3c7")
            else:
                v = grid[i, j]
                ax.text(j, i, "%.0f" % v, ha="center", va="center", fontsize=5.8,
                        color="white" if v > 15 else "#2c3e50")
    ax.set_xticks(range(len(bl)))
    ax.set_xticklabels(["1", "2", "3-4", "≥5"], fontsize=6.8)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["m=1", "m=2", "m=3", "m=4"], fontsize=6.8)
    ax.set_xlabel("buffer $B$", fontsize=7)
    ax.set_title("(c) where retrieve-first hurts\n(% of instances, $n$=1,560)", fontsize=7.6)
    fig.savefig(os.path.join(FIG, "F12_lever_sensitivity.png"))
    plt.close(fig)
    print("F12 ok")


if __name__ == "__main__":
    fig_heat()
    fig_lever()
