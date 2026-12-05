# Liu2023 全量主实验

[返回数据集索引](../../../README.md)

真实训练集有 4,675 个细胞，真实留出集有 1,169 个细胞，覆盖 22 个 Subclass 和 272,544 个天然窗口。各生成方法使用相同的留出集亚类配额。本页集中列出主实验结果、论文图和作图源数据。

| 内容 | 结果与源数据 | 图 |
| --- | --- | --- |
| 跨组学观测分布与评估动机 | [图 2 作图源数据](../../../reports/Figure2_Liu2023_source.json) | [图 2](../../../figures/Figure2_Liu2023_Motivation.pdf) |
| A1–A3 保真性 | [八种方法的完整得分](../../../tables/liu2023保真性评估.csv) · [各面板源数据](../../../reports/Figure4_Liu2023_SourceData/) · [图注与指标口径](../../../reports/Figure4_Liu2023_图注.md) | [图 4](../../../figures/Figure4_Liu2023_Fidelity.pdf) |
| 缺失模式 | [方法得分](../../../reports/Figure4_Liu2023_SourceData/missingness_scores.csv) · [逐细胞缺失窗口数](../../../reports/Figure4_Liu2023_SourceData/missingness_cells.csv) · [输入协议](../../../reports/Figure4_Liu2023_SourceData/missingness_protocol.json) | [结果说明和补充表](../../../../docs/experiments/simDNAm_Liu2023_结果.md#缺失模式保真性) |
| A2 距离分层验证 | [汇总](../../../reports/liu2023_genomic_distance_validation/summary.csv) · [分亚类结果](../../../reports/liu2023_genomic_distance_validation/by_subclass.csv) · [染色体重抽样](../../../reports/liu2023_genomic_distance_validation/chromosome_bootstrap.csv) · [协议](../../../reports/liu2023_genomic_distance_validation/protocol.json) | [图 4b，见图 4](../../../figures/Figure4_Liu2023_Fidelity.pdf) |
| 下游任务 | [九种方法与真实留出的汇总](../../../reports/liu2023_downstream/summary.csv) · [分任务结果和重复](../../../reports/liu2023_downstream/) · [图 5 作图表](../../../reports/Figure5_Liu2023_Downstream_Utility_SourceData.csv) | [三档效应对比图](Figure5_Liu2023_Downstream_Dotplots.pdf) · [全方法评估图与 FDR](../../../reports/liu2023_downstream/figures/) · [绘图 Notebook](../../../../draw/Figure5_Liu2023_Downstream_Dotplots.ipynb) · [图 5](../../../figures/Figure5_Liu2023_Downstream_Utility.pdf) |
| 模型消融 | [三种子汇总](../../../reports/liu2023_simDNAm_ablation/三种子汇总.csv) · [逐种子与配对结果](../../../reports/liu2023_simDNAm_ablation/) | [结果说明](../../../../docs/experiments/simDNAm_Liu2023_结果.md#模型关键组件的消融) |
| 计算效率 | [逐次实测与协议](../../../reports/Figure6_simDNAm/) · [图注](../../../reports/Figure6_simDNAm/Figure6_图注.md) · [源数据压缩包](../../../reports/Figure6_simDNAm/Figure6_Liu2023_SourceData.zip) | [图 6](../../../figures/Figure6_Liu2023_Efficiency.pdf) · [SVG](../../../figures/Figure6_Liu2023_Efficiency.svg) |

## 联合 UMAP 与绘图入口

- 图 4d 展示八种方法。结果可在[图 4](../../../figures/Figure4_Liu2023_Fidelity.pdf)中查看，数据见[逐点坐标](../../../reports/Figure4_Liu2023_SourceData/panel_d_umap.csv.gz)和[参数扫描](../../../reports/Figure4_Liu2023_SourceData/umap_parameter_sweep.csv)。
- 稀有亚类敏感性分析按真实留出每亚类少于 10 个细胞过滤，真实和合成两侧各移除 36 个细胞。[simDNAm 前后对照](../../../figures/Figure4d_RareSubclass_simDNAm.png) · [八方法重拟合总图](../../../figures/Figure4d_RareSubclass_AllMethods.png) · [绘图 Notebook](../../../../draw/Figure4d_RareSubclass_UMAP.ipynb)
- 论文图绘图入口。[图 2](../../../../draw/Figure2_Liu2023_Motivation.ipynb) · [图 4](../../../../draw/Figure4_Liu2023_Fidelity.ipynb) · [图 5](../../../../draw/Figure5_Liu2023_Downstream_Utility.ipynb) · [图 6](../../../../draw/Figure6_Liu2023_Efficiency.ipynb)

[Liu2023 主实验结果说明](../../../../docs/experiments/simDNAm_Liu2023_结果.md) · [评估与复现说明](../../../../evaluate/README.md)
