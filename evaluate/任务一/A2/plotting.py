"""A2 对应实验图。"""
import numpy as np
from evaluate.plotting import plt, plot_name, plot_color, style_axis, save_figure


def plot_distance_comethylation(profiles, output):
    classes = list(profiles["亚类"].unique())
    figure, axes = plt.subplots(1, len(classes), figsize=(4.2 * len(classes), 4.3), squeeze=False)
    references = {"真实留出": ("Real holdout", "#202020", "-"),
                  "独立真实分样": ("Independent real", "#717171", "--"),
                  "真实逐列打乱": ("Shuffled real", "#929292", ":")}
    for axis, subclass in zip(axes[0], classes):
        for method, group in profiles[profiles["亚类"].eq(subclass)].groupby("方法", sort=False):
            label, color, style = references.get(method, (plot_name(method), plot_color(method), "-"))
            axis.plot(np.arange(len(group)), group["远距校正 Pearson"], linestyle=style,
                      color=color, label=label, marker="o", markersize=2)
        axis.axhline(0, color="#C6C6C6", linewidth=0.7, zorder=0)
        axis.set(title=subclass, xlabel="Genomic distance", xticks=range(6),
                 xticklabels=("10 kb", "20–50", "60–100", "110–500", "0.51–2 Mb", "5–10 Mb"))
        axis.tick_params(axis="x", labelsize=8, rotation=30)
        style_axis(axis)
    axes[0, 0].set_ylabel("Excess Pearson r relative to 5–10 Mb")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.17, 1, 1))
    save_figure(figure, output, "A2_distance_comethylation")
