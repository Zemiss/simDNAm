# 核心实验结果

Liu2023 主实验使用 4,675 个真实训练细胞和 1,169 个真实留出细胞，覆盖 22 个 Subclass 与 272,544 个天然窗口。各生成方法使用相同的留出集亚类配额。[评估与复现说明](../evaluate/README.md)

| 实验 | 汇总与源数据 |
| --- | --- |
| 保真性 | [八种方法的 A1–A3 得分](tables/liu2023保真性评估.csv)、[图 4](figures/Figure4_Liu2023_Fidelity.pdf)、[图注与各面板口径](reports/Figure4_Liu2023_图注.md)、[作图源数据](reports/Figure4_Liu2023_SourceData) |
| 下游任务 | [九种方法及真实留出的三项任务得分](reports/liu2023_downstream/summary.csv)、[分任务汇总与运行协议](reports/liu2023_downstream)、[图 5](figures/Figure5_Liu2023_Downstream_Utility.pdf)、[作图源数据](reports/Figure5_Liu2023_Downstream_Utility_SourceData.csv) |
| 模型消融 | [三个配对种子汇总](reports/liu2023_simDNAm_ablation/三种子汇总.csv)、[各变体逐种子指标与生成协议](reports/liu2023_simDNAm_ablation) |
| 计算效率 | [图 6](figures/Figure6_Liu2023_Efficiency.pdf)、[可编辑图](figures/Figure6_Liu2023_Efficiency.svg)、[图注、逐次测量与协议](reports/Figure6_simDNAm) |

[图 2](figures/Figure2_Liu2023_Motivation.pdf)展示比较的动机，[源数据](reports/Figure2_Liu2023_source.json)记录对应取值。[Liu2023 结果说明](../docs/experiments/simDNAm_Liu2023_结果.md)解释主实验发现。A2 的[分亚类结果与染色体重抽样](reports/liu2023_genomic_distance_validation)记录独立真实分样和逐列打乱对照。

## 跨数据集汇总

[逐数据集 CSV](逐数据集表)包含 Liu2021、Liu2023 与 Tian2023 十组历史实验的 40 个已评分组合。各组保留训练细胞至少为 10 个的 Subclass。[过滤记录](Subclass过滤汇总.json)

这些表的 A2 为复制区域对 Pearson。Liu2023 主实验的 A2 使用天然区域的距离分层共甲基化误差。
