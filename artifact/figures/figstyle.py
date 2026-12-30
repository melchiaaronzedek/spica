"""One style for all data figures of the TPDS paper: sans text, open axes, light grid, two method colours.
Canonical order is a solid blue line with filled circles, compatibility order a dashed red line with open squares, baselines are grey."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL, TXT = 3.5, 7.16
BLUE, RED, GREY, INK, INK2, GRID = "#2F6DB5", "#B2182B", "#7a7a7a", "#1a1a1a", "#555555", "#e6e6e6"
CANON = dict(color=BLUE, marker="o", ls="-", mfc=BLUE, mec=BLUE, label="Spica, canonical order")
COMPAT = dict(color=RED, marker="s", ls="--", mfc="white", mec=RED, label="Spica, compatibility order")
FAISS = dict(color=GREY, marker="^", ls="-", mfc=GREY, mec=GREY, label="FAISS")
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "lines.linewidth": 1.1, "lines.markersize": 3.8, "lines.markeredgewidth": 0.8})
def tidy(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
def logticks(ax, axis, ticks, labels=None):
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(matplotlib.ticker.FixedLocator(ticks)); a.set_major_formatter(matplotlib.ticker.FixedFormatter(labels or [f"{t:g}" for t in ticks]))
    a.set_minor_locator(matplotlib.ticker.NullLocator())
