# -*- coding: utf-8 -*-
"""Shared plotting style: consistent colors, print font sizes, DejaVu Sans."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTDIR = os.path.join(ROOT, "figures")
RAW = os.path.join(ROOT, "data", "raw")

# One color, one meaning (consistent across figures)
C_MAIN = "#1a6fb5"    # proposed mechanism / primary series
C_BASE = "#9e9e9e"    # baseline / reference
C_ACCENT = "#d62728"  # emphasis / upper bound / threshold
C_DEC = "#ff7f0e"     # decision-time measure
C_TRUE = "#9467bd"    # true (post-hoc) measure
C_EXEC = "#4d9221"    # execution energy
C_IDLE = "#74b9d9"    # idle / standby energy
C_WAKE = "#c0392b"    # wake-up energy
C_DARK = "#2b2b2b"
C_LINE = "#bbbbbb"
GPU_COLORS = {"A100 SXM": "#d62728", "A100 PCIe": "#1a6fb5",
              "H100 SXM": "#4d9221", "H100 PCIe": "#9467bd", "L40S": "#ff7f0e"}

FSIZE = {"base": 9.0, "label": 9.5, "tick": 8.5, "legend": 8.0,
         "title": 9.5, "ann": 8.5, "panel": 11.0}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "font.size": FSIZE["base"],
    "axes.titlesize": FSIZE["title"],
    "axes.titleweight": "bold",
    "axes.labelsize": FSIZE["label"],
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "xtick.labelsize": FSIZE["tick"],
    "ytick.labelsize": FSIZE["tick"],
    "legend.fontsize": FSIZE["legend"],
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 400,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FSIZE_FIG = {"grid22": (7.4, 5.5), "row12": (7.4, 2.7), "row13": (11.1, 2.7),
             "single": (4.8, 3.2), "arch": (7.4, 4.2)}


def panel(ax, text, x=-0.13, y=1.09):
    ax.text(x, y, "(%s)" % text, transform=ax.transAxes,
            fontsize=FSIZE["panel"], fontweight="bold", va="top", ha="left")


def save(fig, name, pdf=False):
    os.makedirs(OUTDIR, exist_ok=True)
    p = os.path.join(OUTDIR, name)
    fig.savefig(p, bbox_inches="tight")
    if pdf:
        fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved figures/%s" % name)
