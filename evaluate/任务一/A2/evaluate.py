"""A2 评估与绘图命令行入口。"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from data.evaluation import natural_reference_statistics, select_features, imputed_features
from evaluate.runtime import evaluation_main
from evaluate.任务一.A2.genomic_distance import genomic_distance_error
from evaluate.任务一.A2.metrics import spearman_vector
from evaluate.任务一.A2.plotting import plot_distance_comethylation


def evaluate(datasets, rows, methods, natural_count, output, config, region_path=None, *, statistics=None):
    real = datasets["真实数据"]
    print("开始 A2：计算天然区域的距离分层共甲基化误差。", flush=True)
    summary, protocol = genomic_distance_error(datasets, rows, methods, natural_count, seed=config["seed"],
                                              excluded_pairs_csv=config.get("a2_excluded_pairs_csv"))
    summary.to_csv(output / "A2_distance_summary.csv", index=False)
    profiles = []
    for row in protocol["分层结果"]:
        distal = row["各层平均 Pearson"][-1]
        for (lower, upper), count, mean in zip(protocol["距离层（kb）"], row["共同有效区域对数"], row["各层平均 Pearson"]):
            profiles.append({"亚类": row["亚类"], "方法": row["方法"], "距离下限（kb）": lower,
                             "距离上限（kb）": upper, "共同有效区域对数": count, "平均 Pearson": mean,
                             "远距校正 Pearson": mean - distal})
    if profiles:
        profile_table = pd.DataFrame(profiles)
        profile_table.to_csv(output / "A2_distance_profiles.csv", index=False)
        (output / "figures").mkdir(exist_ok=True)
        plot_distance_comethylation(profile_table, output)

    print("仅用真实参照的原始区间拟合中位数、按 Subclass 的 ANOVA。", flush=True)
    fill, scores = statistics if statistics is not None else natural_reference_statistics(
        datasets["训练参照"], rows["训练参照"], natural_count)
    selected = select_features(scores, config["spearman_top_regions"])
    pd.DataFrame({"原region索引": selected, "原region": real.var_names[selected], "ANOVA": scores[selected]}).to_csv(
        output / "A2_natural_selected_regions.csv", index=False)
    spearman_rows = []
    for index, name in enumerate(["真实数据", *methods]):
        vector = spearman_vector(imputed_features(datasets[name], rows[name], selected, fill))
        filename = f"A2_Spearman_{index:02d}.npy"
        np.save(output / filename, vector)
        finite = vector[np.isfinite(vector)]
        spearman_rows.append({"方法": name, "入选原始区域数": len(selected), "区域对数": len(vector),
            "有效区域对数": len(finite), "Spearman均值": finite.mean() if len(finite) else np.nan,
            "Spearman中位数": np.median(finite) if len(finite) else np.nan, "向量文件": filename})
    pd.DataFrame(spearman_rows).to_csv(output / "A2_natural_Spearman_summary.csv", index=False)

    return summary, {"A2": protocol}


def main(argv=None):
    return evaluation_main('A2', evaluate, argv)


if __name__ == '__main__':
    main()
