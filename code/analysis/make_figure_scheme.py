# -*- coding: utf-8 -*-
"""F0: the shop floor and the only real decision, plus the time stamps of one piece.

Pure schematic -- reads no data.  Produces figures/F0_system.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

GREY = "#ecf0f1"
BLUE = "#d6eaf8"
GREEN = "#d5f5e3"
INK = "#2c3e50"
RED = "#c0392b"


def box(ax, x, y, w, h, text, fc=GREY, fs=7.0, ec=INK, lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.06",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4, linespacing=1.25)


def arrow(ax, p, q, color=INK, lw=0.8, style="-|>", ls="-", ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color,
                                 linewidth=lw, linestyle=ls, zorder=2, shrinkA=2, shrinkB=2))


def panel_flow(ax):
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.95)
    ax.axis("off")
    ax.text(0.10, 4.70, "(a) material flow — every arrow is a robot or AGV move",
            fontsize=7.4, color=INK, ha="left")

    y = 2.55
    box(ax, 0.75, y, 1.25, 0.95, "pre-assembly\nlines\n$m$")
    box(ax, 2.55, y, 1.15, 0.80, "shared\nbuffer\n$B$", fc=BLUE)
    box(ax, 4.30, y, 1.05, 0.80, "robot\n(1)", fc=GREEN)
    box(ax, 4.30, 3.72, 1.62, 0.78, "AS/RS store\n($H_5$: unbounded)", fc=BLUE, fs=6.4)
    box(ax, 6.10, y, 1.15, 0.80, "loading\nstation\n$\\kappa$")
    box(ax, 7.75, y, 0.95, 0.80, "AGV\n$K$")
    box(ax, 9.55, y, 1.45, 0.95, "final\nassembly\n$n_f$ per family")

    arrow(ax, (1.38, y), (1.97, y))
    arrow(ax, (3.13, y), (3.77, y))
    arrow(ax, (4.18, 2.95), (4.18, 3.31), color="#e67e22")
    arrow(ax, (4.44, 3.31), (4.44, 2.95), color="#1abc9c")
    arrow(ax, (4.83, y), (5.52, y))
    arrow(ax, (6.68, y), (7.27, y))
    arrow(ax, (8.23, y), (8.82, y))

    # the decision: store and retrieve share one robot
    ax.add_patch(FancyBboxPatch((3.30, 1.20), 2.00, 0.62, boxstyle="round,pad=0.05",
                                facecolor="#fdf2f0", edgecolor=RED, linewidth=0.9,
                                linestyle=(0, (2.5, 1.5)), zorder=3))
    ax.text(4.30, 1.51, "store  or  retrieve?\n(only real decision)", ha="center", va="center",
            fontsize=6.6, color=RED, linespacing=1.25, zorder=4)
    ax.plot([4.30, 4.30], [2.15, 1.82], color=RED, lw=0.7, ls=(0, (2.5, 1.5)), zorder=2)

    ax.text(0.10, 0.72, "orange = store $t^L$ (buffer $\\to$ AS/RS), green = retrieve $t^U$ (AS/RS $\\to$ station)\n"
                        "store and retrieve compete for the SAME single robot;\n"
                        "when both are feasible only one of them can be served now",
            fontsize=6.5, color="#5d6d7e", va="top", linespacing=1.35)
    ax.text(6.55, 0.72, "the gate answers exactly this question;\n"
                        "the six rules only decide WHICH piece",
            fontsize=6.5, color=RED, va="top", linespacing=1.35)


def panel_timeline(ax):
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.80)
    ax.axis("off")
    ax.text(0.10, 3.58, "(b) one piece — the ten time stamps used by the decoder and the MILP",
            fontsize=7.4, color=INK, ha="left")

    segs = [(0.30, 1.35, "pre-assembly\n$[S^S,C^S)$", "#5dade2"),
            (1.35, 1.90, "", "#d6dbdf"),
            (1.90, 2.55, "store\n$t^L$", "#e67e22"),
            (2.55, 4.55, "waiting in the AS/RS\n$[C^L,S^U)$", "#aeb6bf"),
            (4.55, 5.20, "retr.\n$t^U$", "#1abc9c"),
            (5.20, 5.95, "", "#d6dbdf"),
            (5.95, 7.55, "AGV\n$t^A$", "#ec7063"),
            (7.55, 9.65, "final assembly\n$[S^F,C^F)$", "#52be80")]
    y, h = 2.35, 0.58
    for (a, b, lab, col) in segs:
        ax.add_patch(FancyBboxPatch((a, y - h / 2), b - a, h, boxstyle="square,pad=0",
                                    facecolor=col, edgecolor=INK, linewidth=0.6, alpha=0.85))
        if lab:
            ax.text((a + b) / 2, y, lab, ha="center", va="center", fontsize=6.2, linespacing=1.2)

    marks = [(0.30, "$S^S$", 0), (1.35, "$C^S$", 0), (1.90, "$S^L$", 0), (2.55, "$C^L$", 0),
             (4.55, "$S^U$", 0), (5.20, "$C^U$", 0), (5.95, "$S^A$", 0), (7.55, "$C^A$", -1),
             (7.55, "$S^F$", 1), (9.65, "$C^F$", 0)]
    for (t, lab, side) in marks:
        ax.plot([t, t], [y - h / 2 - 0.10, y + h / 2 + 0.10], color=INK, lw=0.6, zorder=4)
        if side == 0:
            ax.text(t, y - h / 2 - 0.18, lab, ha="center", va="top", fontsize=7)
        elif side < 0:
            ax.text(t - 0.10, y - h / 2 - 0.18, lab, ha="right", va="top", fontsize=7)
        else:
            ax.text(t + 0.10, y - h / 2 - 0.18, lab, ha="left", va="top", fontsize=7)

    for (t0, t1, lab) in [(0.30, 1.35, "on a line"), (1.35, 1.90, "buffer"),
                          (5.20, 5.95, "station slot")]:
        ax.annotate("", xy=(t1, y + h / 2 + 0.22), xytext=(t0, y + h / 2 + 0.22),
                    arrowprops=dict(arrowstyle="<->", lw=0.55, color="#7f8c8d"))
        ax.text((t0 + t1) / 2, y + h / 2 + 0.30, lab, ha="center", fontsize=6.0, color="#7f8c8d")

    ax.text(0.10, 1.05,
            "$C^S$: piece leaves the line and enters the buffer   ·   $S^L,C^L$: robot stores it   ·   "
            "$S^U,C^U$: robot retrieves it\n"
            "$S^A,C^A$: AGV trip   ·   the kit starts assembly ($S^F$) when its last piece arrives "
            "and all predecessors are finished",
            fontsize=6.3, color="#5d6d7e", va="top", linespacing=1.45)
    ax.text(0.10, 0.30, "not to scale", fontsize=6.0, color="#bdc3c7", style="italic")


def main():
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 4.4))
    panel_flow(axes[0])
    panel_timeline(axes[1])
    fig.subplots_adjust(hspace=0.06, left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(os.path.join(FIG, "F0_system.png"))
    plt.close(fig)
    print("F0 ok")


if __name__ == "__main__":
    main()
