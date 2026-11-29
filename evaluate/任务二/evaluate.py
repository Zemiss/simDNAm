"""比较真实留出和合成数据上的三项下游任务。"""
import argparse
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from data.evaluation import dense_block, read_labels, select_features
from data.paths import SERVER, require_environment
from evaluate.任务二.spike_in import (DMR_EFFECTS, DMR_METRICS, DMR_MINIMUM_OBS, DMR_REPEATS,
                                          differential_methylation, observed_moments)
from evaluate.plotting import plot_name, plt, save_figure
from evaluate.runtime import run_evaluation


PCA_COMPONENTS = 50
NEIGHBORS = 30
CLUSTER_REPEATS = 3


def select_training_regions(reference, train_rows, natural_count, limit):
    scores = np.full(natural_count, np.nan)
    for start in range(0, natural_count, 512):
        stop = min(start + 512, natural_count)
        n, _, var = observed_moments(dense_block(reference, train_rows, slice(start, stop)))
        scores[start:stop] = np.where((n >= 0.1 * len(train_rows)) & (var > 0), var, np.nan)
    return select_features(scores, limit)


def scaled_features(values, center, scale):
    values -= center
    values[~np.isfinite(values)] = 0
    return (values / scale).astype(np.float32)


def fit_pca(values, seed):
    dimensions = min(PCA_COMPONENTS, len(values) - 1, values.shape[1])
    if dimensions < 2:
        raise ValueError("至少需要两个可变区域和三个细胞进行 PCA")
    return PCA(n_components=dimensions, svd_solver="randomized", random_state=seed).fit(values)


def clustering(values, seed):
    _, _, var = observed_moments(values)
    keep = np.isfinite(var) & (var > 0)
    values = np.where(np.isfinite(values[:, keep]), values[:, keep], np.nan)
    features = scaled_features(values, np.nanmedian(values, axis=0), np.sqrt(var[keep]))
    pca = fit_pca(features, seed)
    coordinates = pca.transform(features)
    k = min(NEIGHBORS, len(features) - 1)
    distance, neighbor = NearestNeighbors(n_neighbors=k).fit(coordinates).kneighbors()
    positive = distance[distance > 0]
    scale = np.median(positive) if positive.size else 1.0
    weights = np.exp(-np.square(distance / scale))
    directed = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(len(features)), k),
                                                     neighbor.ravel())), shape=(len(features), len(features)))
    upper = sparse.triu(directed.maximum(directed.T), k=1, format="coo")
    graph = ig.Graph(n=len(features), edges=list(zip(upper.row.tolist(), upper.col.tolist())), directed=False)
    predictions = []
    try:
        for repeat in range(CLUSTER_REPEATS):
            ig.set_random_number_generator(random.Random(seed + repeat))
            partition = graph.community_leiden(objective_function="modularity", weights=upper.data.tolist())
            predictions.append(np.asarray(partition.membership))
    finally:
        ig.set_random_number_generator(None)
    return predictions, pca.n_components_, k


def evaluate_cell_tasks(datasets, rows, labels, selected, output, seed):
    reference, train_rows = datasets["训练参照"], rows["训练参照"]
    training_labels = read_labels(reference, train_rows)
    train_values = dense_block(reference, train_rows, selected)
    _, _, var = observed_moments(train_values)
    center = np.nanmedian(np.where(np.isfinite(train_values), train_values, np.nan), axis=0)
    scale = np.sqrt(var)
    train_features = scaled_features(train_values, center, scale)
    pca = fit_pca(train_features, seed)
    classifier = KNeighborsClassifier(n_neighbors=min(NEIGHBORS, len(train_features)), weights="distance")
    classifier.fit(pca.transform(train_features), training_labels)
    class_names = np.unique(labels["真实数据"])
    cluster_rows, cluster_predictions, type_rows, type_predictions = [], [], [], []
    for name, target in labels.items():
        item, selected_rows = datasets[name], rows[name]
        values = dense_block(item, selected_rows, selected)
        predictions, dimensions, k = clustering(values, seed)
        for repeat, predicted in enumerate(predictions):
            cluster_rows.append({"方法": name, "种子": seed + repeat, "聚类数": len(np.unique(predicted)),
                                 "PCA维数": dimensions, "近邻数": k, "ARI": adjusted_rand_score(target, predicted)})
            cluster_predictions.append(pd.DataFrame({"方法": name, "种子": seed + repeat,
                                                      "细胞ID": item.obs_names[selected_rows],
                                                      "Subclass": target, "聚类": predicted}))
        predicted = classifier.predict(pca.transform(scaled_features(values, center, scale)))
        type_rows.append({"方法": name, "宏平均F1": f1_score(target, predicted, average="macro",
                                                           labels=class_names, zero_division=0)})
        type_predictions.append(pd.DataFrame({"方法": name, "细胞ID": item.obs_names[selected_rows],
                                             "Subclass": target, "预测Subclass": predicted}))
        print(f"聚类和细胞类型识别完成 {name}", flush=True)

    repeats = pd.DataFrame(cluster_rows)
    cluster = repeats.groupby("方法", sort=False, as_index=False)["ARI"].mean()
    annotation = pd.DataFrame(type_rows)
    cluster.to_csv(output / "clustering_summary.csv", index=False)
    repeats.to_csv(output / "clustering_repeats.csv", index=False)
    annotation.to_csv(output / "annotation_summary.csv", index=False)
    pd.concat(cluster_predictions, ignore_index=True).to_csv(output / "clustering_assignments.csv", index=False)
    pd.concat(type_predictions, ignore_index=True).to_csv(output / "annotation_predictions.csv", index=False)
    return cluster, annotation


def plot_scores(summary, dmr, output):
    names = summary["方法"].tolist()
    positive = DMR_EFFECTS[1:]
    recall = dmr.pivot(index="方法", columns="效应大小", values="有方向召回率").loc[names, list(positive)]
    fdr = dmr.pivot(index="方法", columns="效应大小", values="实测FDR").loc[names, list(DMR_EFFECTS)]
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(10, 4.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 3, 4, 1]})
    panels = [
        (summary[["ARI"]].to_numpy(), ["ARI"], "Clustering", "Blues"),
        (recall.to_numpy(), [f"{value:g}" for value in positive], "DMR recall", "Blues"),
        (fdr.to_numpy(), [f"{value:g}" for value in DMR_EFFECTS], "DMR empirical FDR", "Blues_r"),
        (summary[["宏平均F1"]].to_numpy(), ["Macro F1"], "Annotation", "Blues"),
    ]
    for axis, (values, columns, title, cmap) in zip(axes, panels):
        lower = min(0, values.min())
        axis.imshow(values, vmin=lower, vmax=1, cmap=cmap, aspect="auto")
        axis.set(xticks=np.arange(len(columns)), xticklabels=columns, title=title)
        for (row, col), value in np.ndenumerate(values):
            ratio = (value - lower) / (1 - lower)
            intensity = 1 - ratio if cmap == "Blues_r" else ratio
            axis.text(col, row, f"{value:.3f}", ha="center", va="center",
                      color="white" if intensity > 0.6 else "black", fontsize=8)
    axes[0].set(yticks=np.arange(len(names)), yticklabels=[plot_name(name) for name in names])
    for axis in axes[1:3]:
        axis.set_xlabel("Injected effect (SD)")
    save_figure(fig, output, "downstream_scores")


def evaluate(datasets, rows, methods, natural_count, output, config, region_path=None):
    reference, train_rows = datasets["训练参照"], rows["训练参照"]
    if reference is datasets["真实数据"]:
        raise ValueError("下游评估需要独立真实训练参照")
    seed = config["seed"]
    selected = select_training_regions(reference, train_rows, natural_count, config.get("clustering_regions", 10000))
    pd.DataFrame({"区域": reference.var_names[selected]}).to_csv(output / "clustering_regions.csv", index=False)
    labels = {name: read_labels(datasets[name], rows[name]) for name in ["真实数据", *methods]}
    cluster, annotation = evaluate_cell_tasks(datasets, rows, labels, selected, output, seed)
    dmr, subclasses = differential_methylation(datasets, rows, labels, natural_count, output, seed)
    positive = dmr[dmr["效应大小"] > 0].groupby("方法", as_index=False)[DMR_METRICS].mean()
    summary = cluster.merge(positive, on="方法", validate="one_to_one").merge(annotation, on="方法",
                                                                            validate="one_to_one")
    summary.to_csv(output / "summary.csv", index=False)
    plot_scores(summary, dmr, output)
    return summary, {
        "聚类": {"算法": "PCA → 加权近邻图 → Leiden（modularity，分辨率 1.0）",
                 "PCA维数": PCA_COMPONENTS, "近邻数": NEIGHBORS, "重复": CLUSTER_REPEATS,
                 "igraph版本": ig.__version__},
        "差异甲基化": {"算法": "标准化注入 + 固定窗口 Welch + BH（q ≤ 0.05）",
                       "效应大小": DMR_EFFECTS, "重复": DMR_REPEATS, "每组每区域最少观测": DMR_MINIMUM_OBS,
                       "逐亚类细胞数": subclasses, "汇总": "非零效应等权平均"},
        "细胞类型识别": {"算法": "真实训练 PCA + 距离加权 kNN",
                         "PCA维数": PCA_COMPONENTS, "近邻数": NEIGHBORS},
    }


def main():
    parser = argparse.ArgumentParser(description="聚类、差异甲基化和细胞类型识别下游评估")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        ("config.server.yaml" if SERVER else "config.yaml"))
    args = parser.parse_args()
    require_environment()
    run_evaluation(args.config, "downstream", evaluate)


if __name__ == "__main__":
    main()
