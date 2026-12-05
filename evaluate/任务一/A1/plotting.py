"""文献窗口中各细胞类型的真实与合成甲基化边缘分布。"""
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from data.evaluation import dense_block, read_labels
from evaluate.plotting import plt, plot_name, plot_color, save_figure


def probability_histogram(values, edges):
    """按全部有限原值归一化；越界值单独报告，不压入边缘分箱。"""
    finite = np.asarray(values)[np.isfinite(values)]
    probabilities = np.histogram(finite, bins=edges)[0].astype(float)
    outside = np.nan
    if finite.size:
        probabilities /= finite.size
        outside = np.mean((finite < edges[0]) | (finite > edges[-1]))
    return probabilities, outside, int(finite.size)


def load_plot_regions(real, natural_count, path, assembly):
    """显式读取展示证据清单；不把随机区间或复制尾部当作文献区域。"""
    table = pd.read_csv(path)
    required = {"原region", "展示名称", "基因组版本", "文献来源", "单区域展示", "展示细胞类型"}
    if not required.issubset(table) or table.empty:
        raise ValueError("展示区间清单缺少区域、名称、基因组版本、文献来源或单区域展示信息")
    if table[["原region", "展示名称", "基因组版本", "文献来源"]].isna().any().any():
        raise ValueError("展示区间及文献证据不能为空")
    if not assembly or not table["基因组版本"].eq(assembly).all():
        raise ValueError("展示区间清单的基因组版本与配置不一致")
    indices = real.var_names[:natural_count].get_indexer(table["原region"])
    if np.any(indices < 0) or table["原region"].duplicated().any():
        raise ValueError("展示区间须为互不重复且存在的原始区间，不能使用复制尾部")
    flags = pd.to_numeric(table["单区域展示"], errors="coerce")
    if not flags.isin([0, 1]).all() or flags.sum() != 1:
        raise ValueError("清单须且仅须指定一个单区域展示窗口")
    detail = table.loc[flags.eq(1)].iloc[0]
    levels = str(detail["展示细胞类型"]).split("|")
    if pd.isna(detail["展示细胞类型"]) or any(not level.strip() for level in levels) or len(set(levels)) != len(levels):
        raise ValueError("单区域展示须提供以 | 分隔的不重复真实细胞类型")
    table["单区域展示"] = flags.astype(int)
    table.insert(0, "原region索引", indices)
    return table


def plot_region_by_type(datasets, rows, methods, regions, output):
    detail = regions.loc[regions["单区域展示"].eq(1)].iloc[0]
    levels = detail["展示细胞类型"].split("|")
    # 旧队列将同一皮层类型细分，按清单给出的前缀合并这些亚类。
    prefixes = str(detail.get("展示亚类前缀", "")).split("|") if pd.notna(detail.get("展示亚类前缀")) else []
    if prefixes and len(prefixes) != len(levels):
        raise ValueError("展示亚类前缀须与展示细胞类型一一对应")
    edges = np.linspace(0, 1, 31)
    histograms, source_tables = {}, []
    for name in ["真实数据", *methods]:
        labels = read_labels(datasets[name], rows[name])
        values = dense_block(datasets[name], rows[name], [int(detail["原region索引"])]).ravel()
        for j, level in enumerate(levels):
            mask = labels == level
            if not mask.any() and prefixes:
                mask = np.char.startswith(labels.astype(str), prefixes[j] + " ")
            probability, outside, count = probability_histogram(values[mask], edges)
            histograms[name, level] = probability, outside, count
            source_tables.append(pd.DataFrame({"原region": detail["原region"], "细胞类型": level, "方法": name,
                "分箱左界": edges[:-1], "分箱右界": edges[1:], "概率": probability if count else np.nan,
                "有限值数": count, "越界比例": outside, "细胞数": int(mask.sum())}))

    columns = min(4, len(methods))
    rows_count = (len(methods) + columns - 1) // columns
    fig = plt.figure(figsize=(3.1 * columns + .75, 1.5 + (1.25 * len(levels) + .45) * rows_count),
                     layout="constrained")
    title = f"{detail['展示名称']}  ·  {detail['基因组版本']}  {detail['原region']}"
    fig.suptitle(title, fontsize=12, weight="bold")
    grid = fig.add_gridspec(rows_count * len(levels), columns)
    for i, name in enumerate(methods):
        row, col = divmod(i, columns)
        color = plot_color(name)
        for j, level in enumerate(levels):
            axis = fig.add_subplot(grid[row * len(levels) + j, col])
            real, candidate = histograms["真实数据", level], histograms[name, level]
            for (probs, _, count), fill, line in [(real, "#A6A6A6", "#737D86"), (candidate, color, color)]:
                if count:
                    axis.stairs(probs, edges, fill=True, facecolor=to_rgba(fill, .35), edgecolor=line, linewidth=.85)
            axis.set(xlim=(0, 1), ylim=(0, 1.08), xticks=(0, .5, 1), yticks=(0, .5, 1))
            axis.tick_params(labelsize=7, length=2, labelbottom=j == len(levels) - 1, labelleft=col == 0)
            axis.grid(axis="y", color="#E5ECF0", linewidth=.45)
            axis.set_axisbelow(True)
            if row == rows_count - 1 and j == len(levels) - 1:
                axis.set_xlabel("Methylation fraction", fontsize=8)
            if j == 0:
                axis.set_title(plot_name(name), color=color, weight="bold", fontsize=9)
            if col == 0:
                axis.set_ylabel(level.removesuffix(" CTX Glut"), fontsize=8)
            note = f"n = {real[2]}/{candidate[2]}"
            if candidate[2] and candidate[1] > 0:
                note += f"   Out: {candidate[1]:.1%}"
            axis.text(.97, .94, note, transform=axis.transAxes, va="top", ha="right", fontsize=7,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": .7})
    fig.supylabel("Probability per bin", fontsize=9)
    handles = [Patch(facecolor=to_rgba(c, .35), edgecolor=c, label=label) for c, label in
               [("#737D86", "Held-out real"), ("#8D3971", "Synthetic (color by method)")]]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    regions.loc[regions["单区域展示"].eq(1)].to_csv(output / "marker_region.csv", index=False)
    pd.concat(source_tables, ignore_index=True).to_csv(output / "marginal_histograms.csv", index=False)
    save_figure(fig, output, "marginal_distribution")
