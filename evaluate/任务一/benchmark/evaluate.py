"""从同一批输入执行 A1–A3 完整评估或快速评估。"""
import argparse
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd

from data.evaluation import natural_reference_statistics
from data.paths import PROJECT, SERVER, require_environment
from evaluate.任务一.A1.evaluate import evaluate as evaluate_a1
from evaluate.任务一.A1.metrics import ENDPOINT_ERROR_COLUMN, count_endpoints, endpoint_inflation_error
from evaluate.任务一.A2.evaluate import evaluate as evaluate_a2
from evaluate.任务一.A2.genomic_distance import genomic_distance_error
from evaluate.任务一.A3.evaluate import run_a3
from evaluate.runtime import run_evaluation


def evaluate(datasets, rows, methods, natural_count, output, config, region_path=None, *, quick=False):
    if len(rows["真实数据"]) * 2 <= config["milisi_neighbors"]:
        raise ValueError("合并细胞数必须大于 miLISI 近邻数")
    if quick:
        print("计算 A1 端点比例误差。", flush=True)
        reference_counts = count_endpoints(datasets["真实数据"], rows["真实数据"], natural_count)
        a1 = pd.DataFrame([
            {"方法": name, ENDPOINT_ERROR_COLUMN: endpoint_inflation_error(
                reference_counts, count_endpoints(datasets[name], rows[name], natural_count))}
            for name in methods
        ])
        print("计算 A2 距离分层共甲基化误差。", flush=True)
        a2, a2_protocol = genomic_distance_error(datasets, rows, methods, natural_count, seed=config["seed"],
                                                excluded_pairs_csv=config.get("a2_excluded_pairs_csv"))
    else:
        for experiment in ("A1", "A2", "A3"):
            (output / experiment / "figures").mkdir(parents=True, exist_ok=True)
        a1, _ = evaluate_a1(datasets, rows, methods, natural_count, output / "A1", config, region_path)

    print("拟合真实训练参照的中位数和 ANOVA。", flush=True)
    statistics = natural_reference_statistics(datasets["训练参照"], rows["训练参照"], natural_count)
    if not quick:
        a2, a2_details = evaluate_a2(datasets, rows, methods, natural_count, output / "A2", config,
                                    statistics=statistics)
        a2_protocol = a2_details["A2"]
    a3, protocol = run_a3(datasets, rows, methods, *statistics, output / "A3", config, summary_only=quick)
    endpoint_column = "A1 " + ENDPOINT_ERROR_COLUMN
    a1 = a1.rename(columns={"加权 1-WD": "A1 1-WD", "加权 MSE": "A1 MSE",
                            "加权 Pearson": "A1 Pearson", ENDPOINT_ERROR_COLUMN: endpoint_column})
    columns = ["方法"]
    if not quick:
        columns.extend(["A1 1-WD", "A1 MSE", "A1 Pearson"])
    columns.append(endpoint_column)
    details = {"模式": "快速" if quick else "完整", "A2": a2_protocol, "A3": protocol}
    result = (a1[columns]
              .merge(a2, on="方法")
              .merge(a3[["方法", "miLISI"]].rename(columns={"miLISI": "A3 miLISI"}), on="方法"))
    result.to_csv(output / "summary.csv", index=False)
    return result, details


def main():
    parser = argparse.ArgumentParser(description="A1–A3 模拟数据基准评估")
    parser.add_argument("--mode", choices=("full", "quick"), default="full", help="完整或快速评估")
    parser.add_argument("--config", type=Path, default=PROJECT / "evaluate" /
                        ("config.server.yaml" if SERVER else "config.yaml"))
    args = parser.parse_args()
    require_environment()
    quick = args.mode == "quick"
    run_evaluation(args.config, f"benchmark/{args.mode}", partial(evaluate, quick=quick),
                   compact=quick, uses_plot_regions=not quick)


if __name__ == "__main__":
    main()
