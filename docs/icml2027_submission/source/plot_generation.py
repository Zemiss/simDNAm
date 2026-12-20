"""用论文中报告的汇总值重绘附录的生成结果图。"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter
import numpy as np

OUT = Path(__file__).resolve().parent / "build" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.2,
        "axes.titlesize": 7.7,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)
ink = "#26333d"
gray = "#80909c"
light = "#dbe1e5"
blue = "#2c6684"
orange = "#c87245"
fig, axs = plt.subplots(1, 4, figsize=(6.72, 1.99), width_ratios=(1.30, 0.93, 0.93, 1.20))
fig.subplots_adjust(left=0.062, right=0.994, bottom=0.24, top=0.82, wspace=0.63)


def panel(ax, letter, title, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=light, linewidth=0.46)
    ax.tick_params(length=2.3, pad=2.1, color=gray, labelcolor=ink)
    ax.set_title(title, loc="left", color=ink, pad=4)
    ax.text(
        -0.23,
        1.045,
        letter,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=ink,
        transform=ax.transAxes,
    )
    ax.set_ylabel(ylabel, color=ink, labelpad=2)


def bars(ax, ys, labels, colors):
    xs = np.arange(len(ys))
    ax.bar(xs, ys, width=0.65, color=colors, zorder=2, linewidth=0)
    ax.set_xticks(xs, labels)
    ax.tick_params(axis="x", length=0)
    return xs


ax = axs[0]
panel(ax, "a", "Cell missingness", "Cell W₁ (pp)")
ys = [5.568, 5.518, 1.763, 1.490, 1.396]
bars(ax, ys, ["Col.\nshift", "1", "8", "16", "Row\nresamp."], [gray, blue, blue, blue, gray])
ax.axhline(5.246, ls=(0, (2.5, 2.0)), lw=0.8, color=ink, zorder=3)
ax.text(4.41, 5.37, "K=1 lower bound", ha="right", va="bottom", fontsize=5.8, color=ink)
ax.set(ylim=(0, 6.4), yticks=[0, 2, 4, 6])
ax.text(
    0.50, -0.34, "Coverage groups", transform=ax.transAxes, ha="center", fontsize=6.2, color=ink
)

ax = axs[1]
panel(ax, "b", "Endpoint mass", "Endpoint error (pp)")
bars(ax, [0.462, 56.716], ["Full", "Beta only"], [blue, orange])
ax.set(ylim=(0, 66), yticks=[0, 20, 40, 60])
ax.text(0, 2.8, "0.46", ha="center", fontsize=6.4, color=ink)
ax.text(1, 59.1, "56.72", ha="center", fontsize=6.4, color=ink)

ax = axs[2]
panel(ax, "c", "Co-methylation", "Distance error (×10⁻³)")
bars(ax, [2.81, 5.28], ["Full", "No\nCopula"], [blue, orange])
ax.set(ylim=(0, 6.25), yticks=[0, 2, 4, 6])
for j, v in enumerate([2.81, 5.28]):
    ax.text(j, v + 0.18, f"{v:.2f}", ha="center", fontsize=6.4, color=ink)

ax = axs[3]
panel(ax, "d", "Test agreement", "Recall error (pp)")
xs = np.arange(3)
width = 0.31
ax.bar(xs - width / 2, [3.79, 0.76, 0.88], width, color=blue, label="Welch", zorder=2)
ax.bar(xs + width / 2, [4.70, 1.50, 1.62], width, color=orange, label="U", zorder=2)
ax.set_xticks(xs, ["No\nmask", "1\ngroup", "8\ngroups"])
ax.tick_params(axis="x", length=0)
ax.set(ylim=(0, 5.85), yticks=[0, 2, 4])
ax.legend(
    ncol=2,
    loc="upper right",
    bbox_to_anchor=(1.03, 1.04),
    frameon=False,
    handlelength=0.7,
    columnspacing=0.55,
    handletextpad=0.28,
    fontsize=6.1,
)
for suffix in ("pdf", "svg"):
    fig.savefig(OUT / f"fig_generation.{suffix}")
fig.savefig(OUT / "fig_generation.preview.png", dpi=150)
plt.close(fig)
