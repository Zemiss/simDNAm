"""边缘分布评估与绘图命令行入口。"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
from evaluate.runtime import evaluation_main
from evaluate.任务一.A1.metrics import a1_metrics
from evaluate.任务一.A1.plotting import load_plot_regions, plot_region_by_type

MARGINAL_NAMES = {"加权 1-WD": "边缘分布距离（1-WD）", "加权 MSE": "亚类均值误差（MSE）",
                  "加权 Pearson": "区域均值相关（Pearson）"}


def evaluate(datasets, rows, methods, natural_count, output, config, region_path=None):
    real = datasets["真实数据"]
    if region_path is None:
        raise ValueError("请通过 a1_regions_csv 提供有文献依据的展示清单；不再随机选择区域")
    plot_regions = load_plot_regions(real, natural_count, region_path, config.get("genome_assembly"))
    print("开始计算边缘分布指标和端点比例误差。", flush=True)
    a1_rows, detail_tables = [], []
    for method in methods:
        summary, details = a1_metrics(real, datasets[method], rows["真实数据"], rows[method], natural_count)
        a1_rows.append({"方法": method, **summary})
        details.insert(0, "方法", method)
        detail_tables.append(details)
    a1 = pd.DataFrame(a1_rows).rename(columns=MARGINAL_NAMES)
    details = pd.concat(detail_tables, ignore_index=True)
    a1.to_csv(output / "marginal_summary.csv", index=False)
    details.to_csv(output / "marginal_by_subclass.csv", index=False)
    plot_region_by_type(datasets, rows, config.get("distribution_plot_methods", methods), plot_regions, output)

    summary = a1

    return summary, {}



def main(argv=None):
    return evaluation_main('marginal', evaluate, argv)


if __name__ == '__main__':
    main()
