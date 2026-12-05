"""在真实参照 PCA 空间逐方法联合拟合后的 UMAP 展示。"""
import numpy as np
from matplotlib.lines import Line2D

from evaluate.plotting import plt, plot_name, save_figure


def plot_joint_umap(coordinates, summary, methods, output):
    colors = {"真实": "#2F69A1", "合成": "#D97426"}
    columns = min(4, len(methods))
    rows = (len(methods) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.5 * columns, 2.5 * rows + .6),
                             squeeze=False, layout="constrained")
    scores = summary.set_index("方法")["miLISI"]
    for axis, method in zip(axes.flat, methods):
        local = coordinates.loc[coordinates["方法"].eq(method)]
        ordered = local.iloc[np.random.default_rng(42).permutation(len(local))]
        axis.scatter(ordered["UMAP1"], ordered["UMAP2"], c=ordered["来源"].map(colors),
                     s=.48, alpha=.51, edgecolors="none", linewidths=0, rasterized=True)
        axis.set_aspect("equal", adjustable="box", anchor="N")
        axis.set_axis_off()
        axis.set_title(f"{plot_name(method)}\nmiLISI {scores.loc[method]:.4f}", fontsize=9)
    for axis in axes.flat[len(methods):]:
        axis.remove()
    handles = [Line2D([], [], marker="o", linestyle="none", markeredgewidth=0, markersize=5,
                      color=colors[source], label=label) for source, label in
               [("真实", "Held-out real"), ("合成", "Synthetic")]]
    fig.suptitle("Joint UMAP of held-out real and synthetic cells", fontsize=12, weight="bold")
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    save_figure(fig, output, "joint_umap")
