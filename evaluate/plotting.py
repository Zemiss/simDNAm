"""评估图的共用配色、样式和 PNG/PDF 导出。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


PLOT_COLORS = {"真实数据": "#A6A6A6", "Real": "#A6A6A6",
    "simDNAm": "#8D3971", "DiT": "#3B73B9",
    "Independent_ZOIB": "#527B9D", "PCA_GMM": "#6959A6"}


def plot_name(name):
    return {"真实数据": "Real", "Independent_ZOIB": "Independent ZOIB", "PCA_GMM": "PCA-GMM"}.get(name, name)


def plot_color(name):
    return PLOT_COLORS.get(name, "#3B73B9")


def save_figure(figure, output, stem):
    with plt.rc_context({"pdf.fonttype": 42}):
        for extension in ("png", "pdf"):
            figure.savefig(output / "figures" / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(figure)
