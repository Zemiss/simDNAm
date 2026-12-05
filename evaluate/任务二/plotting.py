"""聚类、细胞类型注释及分效应强度的差异甲基化检出图。"""
import numpy as np
from matplotlib.ticker import MaxNLocator

from evaluate.plotting import plot_color, plot_name, plt, save_figure
from evaluate.任务二.spike_in import DMR_EFFECTS


REAL = "真实数据"
MODEL = "simDNAm"
STYLES = {
    REAL: ("#20252D", "o"), MODEL: ("#8D3971", "D"),
    "Independent_ZOIB": ("#5C7899", "^"), "PCA_GMM": ("#417F7C", "s"),
    "simATAC": ("#776F9B", "v"), "simCAS": ("#946A44", "P"),
    "Standard_VAE": ("#68827C", "X"), "Standard_Latent_Diffusion": ("#887177", "h"),
}
INK, MUTED = "#20252D", "#566271"


def method_labels(names):
    return ["Held-out real" if name == REAL else plot_name(name) for name in names]


def dot_rows(axis, values, names, reference, show_names):
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#909BA5")
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#E5E8ED", linewidth=.6)
    axis.axvline(reference, color="#788593", dashes=(3, 3), linewidth=.9, zorder=2)
    axis.set_ylim(len(names) - .5, -.5)
    axis.set_yticks(range(len(names)), labels=method_labels(names))
    axis.tick_params(axis="y", length=0, labelleft=show_names, labelsize=8.5)
    axis.tick_params(axis="x", length=3, labelsize=8, color="#909BA5")
    if MODEL in names:
        row = names.index(MODEL)
        axis.axhspan(row - .45, row + .45, color="#F6EDF4", linewidth=0, zorder=0)
        if show_names:
            axis.get_yticklabels()[row].set_weight("bold")
    for row, (name, value) in enumerate(zip(names, values)):
        color, marker = STYLES.get(name, (plot_color(name), "o"))
        axis.plot(value, row, linestyle="none", marker=marker, markersize=5.5 if name == MODEL else 4.9,
                  markerfacecolor="white" if name == REAL else color, markeredgecolor=color, zorder=3)


def downstream_figure(summary, dmr, title="Downstream utility"):
    """用实际测得的各档召回率及其相对真实留出的百分点差作图。"""
    scores = summary.set_index("方法", verify_integrity=True)
    names = [name for name in (REAL, MODEL) if name in scores.index]
    names.extend(scores.index[~scores.index.isin(names)])
    scores = scores.loc[names]
    effects = [effect for effect in DMR_EFFECTS if effect > 0]
    recall = 100 * dmr.pivot(index="方法", columns="效应大小", values="有方向召回率").loc[names, effects]
    differences = recall.subtract(recall.loc[REAL], axis="columns")
    extent = max(1, differences.abs().max().max())
    ticks = MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10]).tick_values(-extent, extent)

    fig = plt.figure(figsize=(9.4, max(6.4, 3.1 + .46 * len(names))), facecolor="white")
    layout = fig.add_gridspec(2, 1, left=.207, right=.92, top=.87, bottom=.10, hspace=.88)
    upper = layout[0].subgridspec(1, 2, wspace=.24)
    lower = layout[1].subgridspec(1, len(effects), wspace=.64)
    fig.text(.032, .967, title, color=INK, fontsize=15, weight="bold", va="top")

    for i, (heading, metric, xlabel) in enumerate([
        ("a   Unsupervised clustering", "ARI", "Adjusted Rand index"),
        ("b   Cell-type annotation", "宏平均F1", "Macro-F1"),
    ]):
        ax = fig.add_subplot(upper[i])
        values = scores[metric]
        reference = values.loc[REAL]
        dot_rows(ax, values, names, reference, show_names=i == 0)
        left = min(0, np.floor(4 * values.min()) / 4)
        ax.set(xlim=(left - .025, 1.025), xticks=np.arange(left, 1.01, .25), xlabel=xlabel)
        ax.set_title(heading, loc="left", fontsize=10.5, color=INK, weight="bold", pad=9)
        for row, (name, value) in enumerate(values.items()):
            on_left = value > .87 or (0 < reference - value < .13 and value > left + .13)
            ax.annotate(f"{value:.3f}", (value, row), xytext=(-7 if on_left else 7, 0),
                        textcoords="offset points", va="center", ha="right" if on_left else "left",
                        fontsize=8, color=STYLES[MODEL][0] if name == MODEL else MUTED)

    for i, (effect, strength) in enumerate(zip(effects, ("Weak", "Moderate", "Strong"))):
        ax = fig.add_subplot(lower[i])
        dot_rows(ax, differences[effect], names, 0, show_names=i == 0)
        ax.set(xticks=ticks, xlim=(ticks[0] * 1.08, ticks[-1] * 1.08))
        ax.set_title(f"{strength}  ·  {effect:.1f} SD", loc="left", fontsize=9.5, weight="bold", pad=8)
        ax.text(1.06, 1.05, "Recall", transform=ax.transAxes, fontsize=8, color=MUTED)
        for row, (name, value) in enumerate(recall[effect].items()):
            ax.text(1.06, row, f"{value:.2f}%", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8, color=STYLES[MODEL][0] if name == MODEL else MUTED,
                    weight="bold" if name == MODEL else "normal")
        if i == 0:
            pos = ax.get_position()
            fig.text(pos.x0, pos.y1 + .092, "c   Differential methylation detection",
                     fontsize=10.5, color=INK, weight="bold")
            fig.text(pos.x0, pos.y1 + .058,
                     "Points show the difference from held-out real. Columns give the observed directional recall.",
                     fontsize=8.4, color=MUTED)

    fig.text(.56, .035, "Directional recall difference from held-out real (percentage points)",
             ha="center", fontsize=9, color=INK)
    return fig


def plot_scores(summary, dmr, output):
    save_figure(downstream_figure(summary, dmr), output, "downstream_scores")
