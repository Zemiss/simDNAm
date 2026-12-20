"""复用项目评分器评估条件 Gaussian 的全窗口保真性与组件消融。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
import yaml

from data.evaluation import natural_reference_statistics, read_labels
from data.paths import PROJECT, check_output, matrix_path, require_environment
from evaluate.runtime import run_evaluation
from evaluate.任务一.A1.metrics import a1_metrics, count_endpoints, endpoint_inflation_error
from evaluate.任务一.A2.genomic_distance import genomic_distance_error
from evaluate.任务一.A3.evaluate import run_a3
from evaluate.任务一.benchmark.missingness import missing_counts


def fidelity(datasets, rows, methods, n_regions, output, config, region_path=None):
    real = datasets["真实数据"]
    actual_cell, actual_window = missing_counts(real)
    true_labels = read_labels(real, rows["真实数据"])
    ablation_names = {f"{seed} {arm}" for seed in (42, 43, 44)
                      for arm in ("Gaussian", "关闭Copula", "移除端点质量")}
    if set(methods) == ablation_names:
        for seed in (42, 43, 44):
            reference = datasets[f"{seed} Gaussian"]
            for name in (f"{seed} 关闭Copula", f"{seed} 移除端点质量"):
                candidate = datasets[name]
                if not candidate.obs_names.equals(reference.obs_names):
                    raise ValueError("生成消融细胞顺序与配额模板不一致")
                for left in range(0, n_regions, 2048):
                    slc = slice(left, left + 2048)
                    x, y = reference.X[:, slc], candidate.X[:, slc]
                    if not np.array_equal(np.isnan(x), np.isnan(y)):
                        raise ValueError("同种子生成消融的缺失掩码发生变化")
                    if "端点" in name and ((y == 0.) | (y == 1.)).any():
                        raise ValueError("连续 Beta 消融生成了边界点")

    def summarize(name):
        item = datasets[name]
        labels = read_labels(item, rows[name])
        candidate_cell, candidate_window = missing_counts(item)
        if not pd.Series(labels).value_counts().sort_index().equals(pd.Series(true_labels).value_counts().sort_index()):
            raise ValueError(f"{name} 细胞配额与真实留出不一致")
        wd, _ = a1_metrics(real, item, rows["真实数据"], rows[name], n_regions, chunk_size=1024, distance_only=True)
        cells, r_cells = candidate_cell / n_regions, actual_cell / n_regions
        windows, r_windows = candidate_window / item.n_obs, actual_window / real.n_obs
        print("端点、缺失和边缘分布", name, flush=True)
        endpoints = count_endpoints(item, rows[name], n_regions)
        return {"方法": name, "A1 加权1-WD": wd["加权 1-WD"],
                "端点比例误差（百分点）": endpoint_inflation_error(actual_endpoints, endpoints),
                "真实总体缺失率（%）": 100. * r_cells.mean(), "总体缺失率（%）": 100. * cells.mean(),
                "细胞缺失率1-WD（百分点）": 100. * wasserstein_distance(r_cells, cells),
                "窗口缺失率MAE（百分点）": 100. * np.abs(windows - r_windows).mean(),
                "窗口缺失率Spearman": float(spearmanr(r_windows, windows).statistic)
                if np.ptp(r_windows) and np.ptp(windows) else np.nan}

    actual_endpoints = count_endpoints(real, rows["真实数据"], n_regions)
    with ThreadPoolExecutor(max_workers=2) as pool:
        summary = pd.DataFrame(pool.map(summarize, methods))
    a2, spatial = genomic_distance_error(
        datasets, rows, methods, n_regions, seed=config["seed"],
        excluded_pairs_csv=config["a2_excluded_pairs_csv"],
        match_source=config["a2_match_source"], min_cells=config["a2_min_cells"], autosome_count=config["autosomes"])
    fill, anova = natural_reference_statistics(datasets["训练参照"], rows["训练参照"], n_regions)
    a3, pca = run_a3(datasets, rows, methods, fill, anova, output, config, summary_only=True)
    result = summary.merge(a2, on="方法", validate="one_to_one").merge(a3[["方法", "miLISI"]], on="方法", validate="one_to_one")
    result.to_csv(output / "summary.csv", index=False)
    return result, {"距离分层共甲基化": spatial, "细胞混合度": pca}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--stage", choices=("fidelity", "ablation"), required=True)
    args = parser.parse_args()
    require_environment()

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    paths = dict(inputs["scenarios"][args.scenario])
    reference = inputs["training"][args.scenario]
    real = paths.pop("真实留出")
    if args.stage == "ablation":
        paths = inputs["ablation"]
    paths = {key: str(matrix_path(value)) for key, value in paths.items()}
    real, reference = str(matrix_path(real)), str(matrix_path(reference))
    output = check_output(args.output / args.scenario)
    output.mkdir(parents=True, exist_ok=True)
    human = args.scenario == "Tian2023"
    config = {"real_h5ad": real, "reference_h5ad": reference, "synthetic_h5ad": paths,
              "output_dir": str(output), "seed": 42, "read_in_memory": True, "densify_sparse": True,
              "a2_match_source": args.scenario not in ("Liu2023-10C_190411", "Liu2023-12B_190314"),
              "a2_min_cells": 50 if human else 100, "autosomes": 22 if human else 19,
              "a2_excluded_pairs_csv": str(PROJECT / "simDNAm/内部固定区域对.csv")}
    config_path = output / f"{args.stage}.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    run_evaluation(config_path, args.stage, fidelity, compact=True)


if __name__ == "__main__":
    main()
