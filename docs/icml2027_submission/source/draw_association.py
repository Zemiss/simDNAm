"""基于汇总 CSV 重绘论文图；无手工挑选亚类，不读取单细胞矩阵。"""

from pathlib import Path
import argparse
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

METRICS = ["mean", "zero", "one"]
ORDER = ["K8", "GZC", "simDNAm"]
LEGEND = ["ZOIB + groups", "Grouped ZOIB-Copula", "simDNAm"]

config = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.55,
    "font.size": 7,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "text.color": "#25323b",
    "axes.labelcolor": "#25323b",
    "xtick.color": "#25323b",
    "ytick.color": "#25323b",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "legend.frameon": False,
}


def build(root, out):
    if out.resolve() == Path(__file__).resolve().parent:
        raise ValueError("请将重绘结果写入其他目录，避免覆盖投稿原图。")
    mpl.rcParams.update(config)
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(root / "rho_pairing.csv")
    r = r[(r.min_n == 3) & r.common]
    assert set(r.method) == set(ORDER) and set(r.seed) == {42, 43, 44}
    assert r.split.nunique() == 1
    q = pd.read_csv(root / "summary.csv")
    q = q[q.support == "common"]
    s = pd.read_csv(root / "shift.csv").set_index("subclass")
    classes = sorted(set(r.subclass), key=lambda k: (-s.loc[k, "heldout_n"], k))
    counts = s.loc[classes, "heldout_n"].astype(int).values
    outtab = []
    for m in ["Real", "GZC", "simDNAm"]:
        a = r[r.method == ("GZC" if m == "Real" else m)]
        v = "target" if m == "Real" else "rho"
        means = (
            a.groupby(["subclass", "metric", "seed"])[v]
            .mean()
            .groupby(level=["subclass", "metric"])
            .mean()
            .unstack("metric")
        )
        means = means.reindex(index=classes, columns=METRICS).copy()
        means.insert(0, "n", counts)
        means.insert(0, "method", m)
        means.insert(0, "rank", np.arange(1, len(classes) + 1))
        outtab.append(means)
    source = pd.concat(outtab)
    source.to_csv(out / "fig_association_signed.csv")
    visible = q[((q.kind == "rho") & (q.min_n == 3)) | ((q.kind == "curve") & (q.min_n == 1))]
    visible.to_csv(out / "fig_association_errors.csv", index=False)
    fig = plt.figure(figsize=(6.73, 2.80), facecolor="white")
    palette = LinearSegmentedColormap.from_list(
        "rho", ["#27669b", "#8bb6d7", "#f9f9f7", "#f0ab87", "#aa4328"]
    )
    xleft = [0.060, 0.206, 0.352]
    titles = ["Real", "Grouped + copula", "simDNAm"]
    for j, (start, title, table) in enumerate(zip(xleft, titles, outtab)):
        ax = fig.add_axes([start, 0.235, 0.121, 0.642])
        arr = table[METRICS].to_numpy()
        hm = ax.pcolormesh(
            arr,
            cmap=palette,
            vmin=-1,
            vmax=1,
            shading="flat",
            edgecolors="white",
            linewidth=0.25,
            rasterized=False,
        )
        ax.invert_yaxis()
        ax.set_xticks([0.5, 1.5, 2.5], ["Mean", "Zero", "One"], fontsize=6.2)
        ax.tick_params(length=0, pad=2.4)
        ax.spines[["left", "bottom"]].set_visible(False)
        if j == 0:
            ax.set_yticks(
                np.arange(len(classes)) + 0.5,
                [str(n) for n in counts],
                fontsize=min(6.6, 120 / len(classes)),
            )
            ax.text(
                -0.035,
                1.02,
                "n",
                ha="right",
                va="bottom",
                transform=ax.transAxes,
                fontsize=6.2,
                fontstyle="italic",
            )
        else:
            ax.set_yticks([])
        if (counts >= 10).sum() < len(classes):
            ax.axhline((counts >= 10).sum(), lw=0.8, color="#354b59", ls=(0, (2, 1)))
        if np.isnan(arr).any():
            for k, l in zip(*np.nonzero(np.isnan(arr))):
                ax.text(l + 0.5, k + 0.5, "×", ha="center", va="center", fontsize=6, color="#444")
        fig.text(start - 0.012, 0.936, chr(97 + j), weight="bold", fontsize=9, va="center")
        fig.text(start + 0.06, 0.936, title, ha="center", va="center", fontsize=6.7)
    cax = fig.add_axes([0.096, 0.087, 0.336, 0.034])
    cb = fig.colorbar(hm, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=6.3, length=1.3, pad=1.1)
    fig.text(
        0.264, 0.145, "Missing fraction vs. observed values (Spearman ρ)", ha="center", fontsize=6.5
    )
    fig.text(0.518, 0.936, "d", fontsize=9, weight="bold", va="center")
    fig.text(0.569, 0.936, "Error relative to held-out cells", fontsize=7.6, va="center")
    colors = ["#686d78", "#2d7693", "#c1623a"]
    markers = ["o", "s", "D"]
    for idx, (kind, limit, label, pos) in enumerate(
        [("rho", 3, "Mean |Δρ|", 0.592), ("curve", 1, "Quartile MAE (pp)", 0.806)]
    ):
        ax = fig.add_axes([pos, 0.265, 0.168, 0.53])
        value = visible[visible.kind == kind]
        for y in range(3):
            ax.axhline(y, color="#e8ebed", lw=0.65, zorder=0)
        for i, m in enumerate(ORDER):
            sub = value[value.method == m].set_index("metric").loc[METRICS]
            y = np.arange(3) + 0.20 * (i - 1)
            ax.hlines(y, sub.seed_min, sub.seed_max, color=colors[i], lw=0.9, zorder=1)
            ax.scatter(
                sub.error,
                y,
                s=14,
                c=colors[i],
                marker=markers[i],
                edgecolor="white",
                linewidth=0.28,
                zorder=2,
            )
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xlim(0, 1.1 * value.seed_max.max())
        ax.set_ylim(2.42, -0.42)
        ax.set_yticks(np.arange(3), ["Mean", "Zero", "One"] if idx == 0 else ["", "", ""])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", pad=2)
        ax.set_title(label, pad=4, fontsize=7.1)
        ax.spines["left"].set_color("#bcc5c9")
        ax.spines["bottom"].set_color("#839197")
    handles = [
        Line2D([0], [0], color=col, lw=0.7, marker=mark, ms=3.2)
        for col, mark in zip(colors, markers)
    ]
    fig.legend(
        handles,
        LEGEND,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.742, 0.032),
        frameon=False,
        fontsize=6.7,
        handlelength=1.2,
        columnspacing=1,
        handletextpad=0.5,
        borderpad=0.1,
    )
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(out / ("fig_association." + ext), dpi=450)
    fig.savefig(out / "fig_association_preview.png", dpi=165)
    plt.close(fig)
    print("rows=", len(classes), "counts=", counts.tolist(), "small=", sum(counts < 10))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.input, a.output)
