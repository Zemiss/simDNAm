"""在全维 Liu2023 留出队列评估细胞及窗口层面的缺失率。"""
import argparse
from collections import Counter
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

from data.evaluation import natural_region_count, read_labels, validate_region_axis
from data.paths import PROJECT, SERVER, check_output, require_environment


def missing_counts(item):
    """按行分块遍历 X，分别计数每个细胞和窗口的 NaN。"""
    matrix = item.X
    cell_counts = np.empty(item.n_obs, dtype=np.int64)
    window_counts = np.zeros(item.n_vars, dtype=np.int64)
    for start in range(0, item.n_obs, 32):
        block = matrix[start:start + 32]
        if hasattr(block, "toarray"):
            block = block.toarray()
        if np.isinf(block).any():
            raise ValueError("X 含无穷值，缺失应编码为 NaN")
        missing = np.isnan(block)
        cell_counts[start:start + len(block)] = missing.sum(axis=1)
        window_counts += missing.sum(axis=0)
    return cell_counts, window_counts


def run_missingness(real_path, synthetic_paths, output):
    output = check_output(output)
    real_name = "真实留出"
    sources = {real_name: real_path, **synthetic_paths}
    if len(sources) != len(synthetic_paths) + 1:
        raise ValueError(f"合成方法不能使用保留名称 {real_name}")
    scores, cell_tables, window_table = [], [], {}
    for name, path in sources.items():
        item = ad.read_h5ad(path, backed="r")
        try:
            labels = read_labels(item, np.arange(item.n_obs))
            counts = Counter(labels)
            if name == real_name:
                if (not item.n_obs or not item.n_vars or not item.var_names.is_unique
                        or natural_region_count(item.var_names) != item.n_vars):
                    raise ValueError("真实留出须含细胞和唯一的天然窗口")
                real = item
                real_counts = counts
            else:
                validate_region_axis(real, item)
                if counts != real_counts:
                    raise ValueError(f"{name} 的 Subclass 配额与真实留出不同")
            cell_counts, window_counts = missing_counts(item)
        finally:
            item.file.close()

        cell_rates = cell_counts / item.n_vars
        window_rates = window_counts / item.n_obs
        if name == real_name:
            real_cell_rates, real_window_rates = cell_rates, window_rates
            window_table["窗口"] = item.var_names
        score = {"方法": name, "总体缺失率（%）": 100 * cell_rates.mean()}
        if name != real_name:
            score["细胞缺失率 1-WD（百分点）"] = 100 * wasserstein_distance(real_cell_rates, cell_rates)
            score["窗口缺失率 MAE（百分点）"] = 100 * np.abs(real_window_rates - window_rates).mean()
            score["窗口缺失率 Spearman"] = (
                float(spearmanr(real_window_rates, window_rates).statistic)
                if np.ptp(real_window_rates) and np.ptp(window_rates) else np.nan
            )
        scores.append(score)
        cell_tables.append(pd.DataFrame({"方法": name, "Subclass": labels, "缺失窗口数": cell_counts}))
        window_table[name] = window_counts
        print(f"已计算 {name} 的缺失率，{item.n_obs} 个细胞 × {item.n_vars} 个窗口。", flush=True)

    summary = pd.DataFrame(scores)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv", index=False)
    pd.concat(cell_tables, ignore_index=True).to_csv(output / "cell_missingness.csv", index=False)
    pd.DataFrame(window_table).to_csv(output / "window_missingness.csv.gz", index=False)
    protocol = {"缺失编码": "X 中的 NaN，精确 0 视为观测", "细胞数": real.n_obs, "天然窗口数": real.n_vars,
                "各方法的 Subclass 配额": dict(sorted(real_counts.items())),
                "输入矩阵": {name: str(path) for name, path in sources.items()}}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    from evaluate.runtime import load_config

    parser = argparse.ArgumentParser(description="独立评估全量发布矩阵的缺失保真性")
    parser.add_argument("--config", type=Path, default=PROJECT / "evaluate" /
                        ("config.server.yaml" if SERVER else "config.yaml"))
    args = parser.parse_args()
    require_environment()
    config_path = args.config.resolve()
    config = load_config(config_path)
    real = (config_path.parent / config["real_h5ad"]).resolve()
    methods = {name: (config_path.parent / path).resolve() for name, path in config["synthetic_h5ad"].items()}
    output = config_path.parent / config["output_dir"] / "benchmark/missingness"
    print(run_missingness(real, methods, output).to_string(index=False))


if __name__ == "__main__":
    main()
