"""比较同一二值窗口轴上的 scDesign3、独立 Bernoulli 与 simDNAm 二值投影。"""
import argparse
from contextlib import ExitStack
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA

from data.evaluation import dense_block, read_labels, validate_region_axis
from data.paths import check_output, require_environment
from evaluate.任务一.A2.genomic_distance import pearson_by_pair
from evaluate.任务一.A3.metrics import milisi


WINDOW_COUNT = 2048


def project_binary(values):
    return np.where(np.isfinite(values), values >= .5, np.nan).astype(np.float32)


def prepare(prepared_inputs, output):
    """在同一真实训练集的既有 4096 高变面板内按二值方差选窗。"""
    training = pd.read_csv(prepared_inputs / "train_4096.tsv.gz", sep="\t")
    projected = project_binary(training.to_numpy())
    if not np.isfinite(projected).all():
        raise ValueError("scDesign3 共享训练输入须已用真实训练中位数填补")
    variance = projected.var(axis=0)
    selected = np.sort(np.argsort(-variance, kind="stable")[:WINDOW_COUNT])
    windows = training.columns[selected]
    pd.DataFrame(projected[:, selected], columns=windows).to_csv(
        output / f"train_{WINDOW_COUNT}.tsv.gz", sep="\t", index=False)
    pd.DataFrame({"window": windows}).to_csv(output / "windows.csv", index=False)
    labels = pd.read_csv(prepared_inputs / "labels.csv")
    labels.to_csv(output / "labels.csv", index=False)


def score(output, real_path, synthetic_path):
    seed = 42
    rng = np.random.default_rng(seed)
    training = pd.read_csv(output / f"train_{WINDOW_COUNT}.tsv.gz", sep="\t")
    windows = training.columns
    train_labels = pd.read_csv(output / "labels.csv")["Subclass"].to_numpy(dtype=str)
    scdesign = pd.read_csv(output / f"simulated_{WINDOW_COUNT}.tsv.gz", sep="\t")
    scdesign_labels = pd.read_csv(output / f"covariates_{WINDOW_COUNT}.csv")["Subclass"].to_numpy(dtype=str)
    if len(scdesign) != len(scdesign_labels) or not set(np.unique(scdesign[windows])).issubset({0, 1}):
        raise ValueError("scDesign3 输出和二值表型标签不匹配")

    with ExitStack() as stack:
        items = [ad.read_h5ad(path, backed="r") for path in (real_path, synthetic_path)]
        for item in items:
            stack.callback(item.file.close)
        real, synthetic = items
        validate_region_axis(real, synthetic)
        selected = real.var_names.get_indexer(windows)
        if (selected < 0).any():
            raise ValueError("二值窗口与原始矩阵区域名不一致")
        target = read_labels(real, np.arange(real.n_obs))
        synthetic_labels = read_labels(synthetic, np.arange(synthetic.n_obs))
        truth = project_binary(dense_block(real, np.arange(real.n_obs), selected))
        projected = project_binary(dense_block(synthetic, np.arange(synthetic.n_obs), selected))

    classes, quotas = np.unique(target, return_counts=True)
    bernoulli, design_rows = [], []
    for label, quota in zip(classes, quotas):
        group = training.loc[train_labels == label].to_numpy()
        probability = (group.sum(axis=0) + .5) / (len(group) + 1)
        bernoulli.append((rng.random((quota, len(windows))) < probability).astype(np.float32))
        donor = np.flatnonzero(scdesign_labels == label)
        if len(donor) < quota:
            raise ValueError(f"scDesign3 的 {label} 细胞数不足以匹配留出配额")
        design_rows.extend(rng.choice(donor, quota, replace=False))
    labels = np.repeat(classes, quotas)
    matrices = {"Held-out real": (truth, target), "simDNAm projected": (projected, synthetic_labels),
                "Independent Bernoulli": (np.concatenate(bernoulli), labels),
                "scDesign3 binomial": (scdesign[windows].to_numpy(dtype=np.float32)[design_rows], labels)}
    center = training.mean(axis=0).to_numpy()
    pca = PCA(n_components=50, random_state=seed, svd_solver="randomized").fit(training.to_numpy())
    ref = pca.transform(np.where(np.isfinite(truth), truth, center))
    pairs = np.unique(np.sort(rng.integers(0, len(windows), size=(12000, 2)), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = pairs[rng.choice(len(pairs), 10000, replace=False)]
    large = classes[np.argsort(-quotas, kind="stable")[:3]]
    pair_scores = {name: np.stack([pearson_by_pair(values[group == label], pairs) for label in large])
                   for name, (values, group) in matrices.items()}
    common = np.logical_and.reduce([np.isfinite(value) for value in pair_scores.values()])
    if not common.any(axis=1).all():
        raise ValueError("存在没有共同有效区域对的亚类")
    reference = pair_scores["Held-out real"]
    records = []
    for name, (values, group) in matrices.items():
        error = np.abs(pair_scores[name] - reference)
        mix = (np.nan if name == "Held-out real" else
               float(milisi(ref, target, pca.transform(np.where(np.isfinite(values), values, center)), group, 30)[0]))
        records.append({"method": name, "windows": len(windows), "cells": len(values),
                        "observed_positive_pp": 100 * np.nanmean(values),
                        "missing_pp": 100 * (~np.isfinite(values)).mean(),
                        "missing_1wd_pp": 100 * wasserstein_distance(np.isnan(values).mean(1), np.isnan(truth).mean(1)),
                        "pearson_mae": np.mean([row[mask].mean() for row, mask in zip(error, common)]),
                        "common_pairs": int(common.sum()), "miLISI": mix})
    pd.DataFrame(records).to_csv(output / "binary_fidelity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--synthetic", type=Path)
    args = parser.parse_args()
    require_environment()
    output = check_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.operation == "prepare":
        prepare(args.prepared, output)
    else:
        score(output, args.real, args.synthetic)


if __name__ == "__main__":
    main()
