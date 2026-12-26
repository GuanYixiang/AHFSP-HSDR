# -*- coding: utf-8 -*-
"""Figures for the consolidated result analysis (2026-12-01). English labels, 300 dpi.

Run analyze_all.py first (it writes tables/master_1560.csv and T13_*).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
T = os.path.join(ROOT, "data", "tables")
FIG = os.path.join(ROOT, "figures")
D1 = os.path.join(ROOT, "data")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.7, "grid.linewidth": 0.4,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
})
m = pd.read_csv(os.path.join(T, "master_1560.csv"))
g = m[m["obj"].notna()].copy()
with open(os.path.join(T, "T6_friedman.txt"), encoding="utf-8") as f:
    _txt = f.read()
CD = float(_txt.split("CD=")[1].split()[0])


def imp(col, ref="ref", df=m):
    return (df[ref] - df[col]) / df[ref] * 100.0


# ------------------------------------------------------------------ F1 mean ranks + CD
def fig_ranks():
    t6 = pd.read_csv(os.path.join(T, "T6_friedman_ranks.csv")).sort_values("rank", ascending=False)
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    y = np.arange(len(t6))
    hot = ("V5", "SA+retr", "MWKR+retr")
    warm = ("OSRA", "SA", "V0")
    colors = ["#c0392b" if s in hot else ("#e67e22" if s in warm else "#7f8c8d") for s in t6["method"]]
    ax.barh(y, t6["rank"], color=colors, height=0.62, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(t6["method"])
    ax.set_xlabel("mean rank over the de-duplicated set (lower is better)")
    ax.set_xlim(0, 13.6)
    for yi, v in zip(y, t6["rank"]):
        ax.text(v + 0.14, yi, "%.2f" % v, va="center", fontsize=6.5)
    ax.grid(axis="x", ls=":", lw=0.4)
    ax.set_title("Friedman / Nemenyi, k=12 methods, CD=%.2f" % CD)
    fig.savefig(os.path.join(FIG, "F1_mean_ranks.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F2 LB gap
def fig_lbgap():
    order = ["MWKR", "SA", "V0", "OSRA", "MWKR+retr", "SA+retr", "V5"]
    cols = {"MWKR": "ref", "SA": "cmax_sa", "V0": "V0", "OSRA": "cmax_osra",
            "MWKR+retr": "Rinf_u", "SA+retr": "cmax_sar", "V5": "V5u"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.42})
    ax = axes[0]
    data = [(g[cols[k]] - g["lb"]) / g["lb"] * 100 for k in order]
    bp = ax.boxplot(data, vert=False, showfliers=False, widths=0.6, patch_artist=True, whis=(5, 95))
    for patch, k in zip(bp["boxes"], order):
        patch.set_facecolor("#c0392b" if k == "V5" else
                            ("#e67e22" if k in ("MWKR+retr", "OSRA", "SA+retr") else "#bdc3c7"))
        patch.set_edgecolor("k")
        patch.set_linewidth(0.6)
    for med in bp["medians"]:
        med.set_color("k")
        med.set_linewidth(0.9)
    ax.set_yticks(np.arange(1, len(order) + 1))
    ax.set_yticklabels(order)
    ax.set_xlabel("gap to the valid lower bound [%]  (whiskers: 5-95 percentile)")
    ax.set_xlim(-2, 95)
    ax.grid(axis="x", ls=":", lw=0.4)
    ax.set_title("(a) distance to LB, %d instances" % len(g))
    ax = axes[1]
    fr = [(np.asarray(d) <= 1).mean() * 100 for d in data]
    fr5 = [(np.asarray(d) <= 5).mean() * 100 for d in data]
    y = np.arange(len(order))
    ax.barh(y - 0.19, fr, height=0.36, color="#2c3e50", label="within 1% of LB")
    ax.barh(y + 0.19, fr5, height=0.36, color="#95a5a6", label="within 5% of LB")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("% of instances")
    ax.set_xlim(0, 78)
    ax.legend(loc="lower left", bbox_to_anchor=(1.02, 0.02), frameon=False, fontsize=6)
    ax.grid(axis="x", ls=":", lw=0.4)
    ax.set_title("(b) share of instances close to the LB")
    fig.savefig(os.path.join(FIG, "F2_lb_gap.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F3 blocks
def fig_blocks():
    t2 = pd.read_csv(os.path.join(T, "T2_blocks.csv"))
    series = [("V0", "V0 (6 rules)", "#bdc3c7"), ("OSRA", "OSRA (446 sims)", "#f39c12"),
              ("SA", "SA (447 sims)", "#8e44ad"), ("MWKR+retr", "MWKR+retr (1 DES)", "#2980b9"),
              ("V5", "V5 (6 DES)", "#c0392b"), ("SA+retr", "SA+retr (447 sims)", "#16a085")]
    x = np.arange(len(t2))
    w = 0.14
    fig, ax = plt.subplots(figsize=(6.9, 2.7))
    for i, (c, lab, col) in enumerate(series):
        ax.bar(x + (i - 2.5) * w, t2[c], width=w, label=lab, color=col, edgecolor="k", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\nN~%d" % (b, n) for b, n in zip(t2["design"], t2["N_med"])], fontsize=6.5)
    ax.set_ylabel("mean improvement over MWKR [%]")
    ax.set_ylim(-1, 19.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False)
    fig.savefig(os.path.join(FIG, "F3_blocks.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F4 SA anytime, two gates
def fig_sa():
    sa = pd.read_csv(os.path.join(D1, "results_sa_budget.csv"))
    sar = pd.read_csv(os.path.join(D1, "results_sa_budget_retr.csv"))
    cp = [50, 100, 200, 400, 800, 1600]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
    for ax, d, ttl, col, note in (
            (axes[0], sa, "(a) SA on the official 0.5B gate", "#c0392b",
             "0/92 improve after eval 50"),
            (axes[1], sar, "(b) SA on the retrieve-first gate", "#16a085",
             "48/92 still improve after eval 50")):
        sub = d[d["best_1600"].notna()]
        start = sub["cmax_mwkr"] if "cmax_start" not in sub else sub["cmax_start"]
        ys = [((start - sub["best_%d" % c]) / start * 100).to_numpy() for c in cp]
        ax.set_ylim(-0.06, 2.6)
        for i in range(len(sub)):
            ax.plot(cp, [ys[k][i] for k in range(len(cp))], color="#95a5a6", lw=0.35, alpha=0.55, zorder=1)
        mean = [y.mean() for y in ys]
        ax.plot(cp, mean, color=col, lw=1.5, marker="o", ms=2.8, zorder=3, label="mean (n=%d)" % len(sub))
        ax.set_xscale("log")
        ax.set_xticks(cp)
        ax.set_xticklabels([str(c) for c in cp])
        ax.set_xlabel("evaluations spent (matched to OSRA per instance)")
        ax.grid(ls=":", lw=0.4)
        ax.set_title(ttl)
        ax.legend(frameon=False, loc="upper left")
        ax.text(0.03, 0.06, note, transform=ax.transAxes, fontsize=6.4, color=col,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    axes[0].set_ylabel("best-so-far gain over own start [%]")
    fig.savefig(os.path.join(FIG, "F4_sa_anytime.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F5 MILP
def fig_milp():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    ax = axes[0]
    blocks = ["S1", "S2", "S3", "T3", "T4", "T4b"]
    marks = dict(zip(blocks, ["o", "s", "^", "D", "v", "P"]))
    for b in blocks:
        d = g[g["design"] == b]
        ax.scatter(d["N"], d["gap_pct"], s=7, marker=marks[b], alpha=0.75, label=b, linewidths=0)
    ax.set_xlabel("N (pieces)")
    ax.set_ylabel("MILP gap to its own bound [%]")
    ax.set_ylim(-1.5, 58)
    ax.grid(ls=":", lw=0.4)
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              markerscale=1.6, handletextpad=0.2, columnspacing=0.7)
    ax.set_title("(a) 300 s warm-started Gurobi")
    ax = axes[1]
    tol = 1e-3
    col = np.where(g["obj"] < g["V5u"] - tol, "#2980b9",
                   np.where(g["obj"] > g["V5u"] + tol, "#c0392b", "#bdc3c7"))
    ax.scatter(g["obj"], g["V5u"], s=7, c=col, linewidths=0, alpha=0.8)
    lim = [g["obj"].min() * 0.9, g["obj"].max() * 1.1]
    ax.plot(lim, lim, "k--", lw=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("MILP incumbent $C_{max}$")
    ax.set_ylabel("V5 $C_{max}$ (6 DES)")
    ax.set_title("(b) V5 better on %d/%d" % ((g["obj"] > g["V5u"] + tol).sum(), len(g)))
    ax.grid(ls=":", lw=0.4)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=l, ms=3) for c, l in
               [("#c0392b", "V5 better"), ("#bdc3c7", "equal"), ("#2980b9", "MILP better")]]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=6)
    ax = axes[2]
    ax.scatter(g["obj_r1"], g["obj_r2"], s=7, color="#34495e", linewidths=0, alpha=0.7)
    lim = [g[["obj_r1", "obj_r2"]].min().min() * 0.9, g[["obj_r1", "obj_r2"]].max().max() * 1.1]
    ax.plot(lim, lim, "k--", lw=0.6)
    nd = int((np.abs(g["obj_r1"] - g["obj_r2"]) > 1e-6).sum())
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("run 1 incumbent $C_{max}$")
    ax.set_ylabel("run 2 incumbent $C_{max}$")
    ax.set_title("(c) two identical runs: %d/%d differ" % (nd, len(g)))
    ax.grid(ls=":", lw=0.4)
    fig.savefig(os.path.join(FIG, "F5_milp.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F6 axis decomposition
def fig_axes():
    t1 = pd.read_csv(os.path.join(T, "T1_methods.csv"))
    pick = [("SA (447 sims)", "SA"), ("V0 (6 rules, 6 sims)", "V0"), ("OSRA (446 sims)", "OSRA"),
            ("MWKR + retr (1 DES)", "MWKR+retr (no guard)"), ("V5 = 6 x retr (6 DES)", "V5 (no guard)"),
            ("SA + retr (447 sims)", "SA+retr")]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    vals, labs, cols = [], [], []
    for lab, key in pick:
        r = t1[t1["method"] == key].iloc[0]
        vals.append(r["mean_%"]); labs.append(lab)
        cols.append("#c0392b" if key in ("MWKR+retr (no guard)", "V5 (no guard)") else
                    ("#16a085" if key == "SA+retr" else "#bdc3c7"))
    y = np.arange(len(vals))
    ax.barh(y, vals, color=cols, height=0.62, edgecolor="k", linewidth=0.4, zorder=3)
    for yi, v in zip(y, vals):
        ax.text(v + 0.15, yi, "%.2f" % v, va="center", fontsize=6.5)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=6.5)
    ax.set_xlabel("mean improvement over MWKR (official gate) [%]")
    ax.set_xlim(0, 13.4)
    ax.set_ylim(-0.6, 5.95)
    ax.grid(axis="x", ls=":", lw=0.4)
    ax.axhline(2.5, color="k", lw=0.6, ls="--")
    ax.text(13.3, 1.95, "scheduling axis", ha="right", va="center", fontsize=6.3, color="#555555")
    ax.text(13.3, 5.62, "gate axis", ha="right", va="center", fontsize=6.3, color="#c0392b")
    fig.savefig(os.path.join(FIG, "F6_axes.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F7 pairwise
def fig_pairwise():
    t9 = pd.read_csv(os.path.join(T, "T9_pairwise.csv"), index_col=0)
    v = t9.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    im = ax.imshow(v, cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(t9))); ax.set_xticklabels(t9.columns, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(t9))); ax.set_yticklabels(t9.index, fontsize=6.5)
    for i in range(len(t9)):
        for j in range(len(t9)):
            if i != j and v[i, j] == v[i, j]:
                ax.text(j, i, "%.0f" % v[i, j], ha="center", va="center", fontsize=5.6,
                        color="white" if v[i, j] > 60 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("% of instances where the row is strictly better", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("pairwise win rate (n=1,560)")
    fig.savefig(os.path.join(FIG, "F7_pairwise.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F8 by m
def fig_by_m():
    t11 = pd.read_csv(os.path.join(T, "T11_by_m.csv"))
    series = [("V0", "V0 (6 rules)", "#bdc3c7"), ("OSRA", "OSRA (446 sims)", "#f39c12"),
              ("SA", "SA (447 sims)", "#8e44ad"), ("MWKR+retr", "MWKR+retr (1 DES)", "#2980b9"),
              ("V5", "V5 (6 DES)", "#c0392b"), ("SA+retr", "SA+retr (447 sims)", "#16a085")]
    x = np.arange(len(t11)); w = 0.14
    fig, ax = plt.subplots(figsize=(3.8, 2.5))
    for i, (c, lab, col) in enumerate(series):
        ax.bar(x + (i - 2.5) * w, t11[c], width=w, label=lab, color=col, edgecolor="k", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(["m=%d\nn=%d" % (mm, nn) for mm, nn in zip(t11["m"], t11["n"])], fontsize=6.5)
    ax.set_xlabel("pre-assembly lines $m$")
    ax.set_ylabel("mean improvement over MWKR [%]")
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.26), frameon=False, fontsize=5.8)
    fig.savefig(os.path.join(FIG, "F8_by_m.png"))
    plt.close(fig)


# ------------------------------------------------------------------ F9 where the search helps
def fig_where():
    byN = pd.read_csv(os.path.join(T, "T13_sa_retr_by_NK.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7))
    ax = axes[0]
    Ns = [n for n in sorted(byN["N"].unique())
          if len(byN[(byN.N == n) & (byN.K == 1)]) and len(byN[(byN.N == n) & (byN.K == 2)])]
    x = np.arange(len(Ns))
    v1 = [float(byN[(byN.N == n) & (byN.K == 1)].iloc[0]["own_mean%"]) for n in Ns]
    v2 = [float(byN[(byN.N == n) & (byN.K == 2)].iloc[0]["own_mean%"]) for n in Ns]
    ax.bar(x - 0.19, v1, width=0.38, color="#95a5a6", label="K=1 (one AGV)", edgecolor="k", linewidth=0.3)
    ax.bar(x + 0.19, v2, width=0.38, color="#16a085", label="K=2 (two AGVs)", edgecolor="k", linewidth=0.3)
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi + 0.19, b + 0.07, "%.2f" % b, ha="center", fontsize=5.8, color="#0e6655")
    k1220 = Ns.index(1220) if 1220 in Ns else None
    if k1220 is not None:
        ax.text(k1220 - 0.19, 0.16, "%.2f" % v1[k1220], ha="center", fontsize=5.8, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in Ns], fontsize=6.5)
    ax.set_xlabel("N (pieces); only sizes that contain both K")
    ax.set_ylabel("SA gain over its own start [%]")
    ax.set_ylim(0, 5.2)
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(a) same N, same budget rule")
    ax = axes[1]
    fac = pd.read_csv(os.path.join(T, "T13_sa_retr_factors.csv"))
    keep = ["K", "kappa", "m", "nf"]
    cols = {"K": ["1", "2"], "kappa": ["0", "1", "2"], "m": ["1", "2", "3", "4"], "nf": ["1", "2"]}
    labels, vals, colors = [], [], []
    pal = {"K": "#16a085", "kappa": "#2980b9", "m": "#c0392b", "nf": "#8e44ad"}
    for f in keep:
        for lev in cols[f]:
            r = fac[(fac.factor == f) & (fac.level.astype(str) == lev)]
            if len(r) == 0:
                continue
            labels.append("%s=%s" % (f, lev)); vals.append(r.iloc[0]["own_mean%"])
            colors.append(pal[f])
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, edgecolor="k", linewidth=0.3, width=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("mean gain over own start [%]")
    ax.grid(axis="y", ls=":", lw=0.4)
    ax.set_title("(b) the gain is where the AGV has slack")
    fig.savefig(os.path.join(FIG, "F9_where_search_helps.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_ranks(); print("F1 ok")
    fig_lbgap(); print("F2 ok")
    fig_blocks(); print("F3 ok")
    fig_sa(); print("F4 ok")
    fig_milp(); print("F5 ok")
    fig_axes(); print("F6 ok")
    fig_pairwise(); print("F7 ok")
    fig_by_m(); print("F8 ok")
    fig_where(); print("F9 ok")

