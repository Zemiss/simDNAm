# 各数据集结果与图

按 Liu2021、Liu2023 和 Tian2023 浏览。11 个统一评估队列各有保真性、缺失模式、下游评估、A2 天然区域 Spearman 和联合 UMAP 高清图。Liu2023 全量主实验另有论文图、消融和效率结果。

跨队列联合 UMAP 每页展示九种模拟方法，蓝色为真实留出，橙色为对应方法的合成细胞。Liu2021 与 Tian2023 的全量队列分别合并本项目已有的三个 GSE，使用各自的全量训练划分。

## 三个全量队列的当前评估图

每个队列各有一张八方法边缘分布图、一张八方法联合 UMAP，以及一张包含九种生成方法和真实留出的下游五面板图。仓库中的 PDF 同目录提供对应的 PNG。Liu2023 和 Tian2023 的边缘分布图保存在服务器输出根目录下对应队列的 `figures/marginal_distribution.pdf`。

| 队列 | 边缘分布 | 联合 UMAP | 下游五面板 |
| --- | --- | --- | --- |
| Liu2021 | [Rasgrf2](datasets/liu2021/full/figures/marginal_distribution.pdf) | [联合 UMAP](datasets/liu2021/full/figures/joint_umap.pdf) | [聚类、注释和三档差异检出](datasets/liu2021/full/figures/downstream_scores.pdf) |
| Liu2023 | Rasgrf2（服务器） | [联合 UMAP](datasets/liu2023/full/figures/joint_umap.pdf) | [聚类、注释和三档差异检出](datasets/liu2023/full/figures/downstream_scores.pdf) |
| Tian2023 | 人类少突胶质细胞标记（服务器） | [联合 UMAP](datasets/tian2023/full/figures/joint_umap.pdf) | [聚类、注释和三档差异检出](datasets/tian2023/full/figures/downstream_scores.pdf) |

各队列目录中的 `主图绘图源数据.zip` 包含本地绘图所需数据。文献位点、基因组版本与服务器绘图步骤见[绘图 Notebook](../draw/Three_Primary_Cohorts_Evaluation.ipynb)。

## Liu2021

| 队列 | 真实训练 / 留出细胞 | 留出亚类 | 结果 | 图 |
| --- | ---: | ---: | --- | --- |
| 全量 | 2,092 / 533 | 41 | [保真性](datasets/liu2021/full/保真性.csv) · [缺失模式](datasets/liu2021/full/缺失模式.csv) · [下游评估](datasets/liu2021/full/下游评估.csv) · [A2 Spearman](datasets/liu2021/full/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2021/full/联合UMAP.png) |
| GSE130553 | 893 / 224 | 13 | [保真性](datasets/liu2021/GSE130553/保真性.csv) · [缺失模式](datasets/liu2021/GSE130553/缺失模式.csv) · [下游评估](datasets/liu2021/GSE130553/下游评估.csv) · [A2 Spearman](datasets/liu2021/GSE130553/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2021/GSE130553/联合UMAP.png) |
| GSE131354 | 144 / 37 | 8 | [保真性](datasets/liu2021/GSE131354/保真性.csv) · [缺失模式](datasets/liu2021/GSE131354/缺失模式.csv) · [下游评估](datasets/liu2021/GSE131354/下游评估.csv) · [A2 Spearman](datasets/liu2021/GSE131354/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2021/GSE131354/联合UMAP.png) |
| GSE131360 | 816 / 206 | 25 | [保真性](datasets/liu2021/GSE131360/保真性.csv) · [缺失模式](datasets/liu2021/GSE131360/缺失模式.csv) · [下游评估](datasets/liu2021/GSE131360/下游评估.csv) · [A2 Spearman](datasets/liu2021/GSE131360/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2021/GSE131360/联合UMAP.png) |

## Liu2023

| 队列 | 真实训练 / 留出细胞 | 留出亚类 | 结果 | 图 |
| --- | ---: | ---: | --- | --- |
| 全量主实验 | 4,675 / 1,169 | 22 | [保真性、缺失、下游、消融和效率](datasets/liu2023/full/README.md) | [图 2、4、5、6 与 UMAP](datasets/liu2023/full/README.md) |
| GSE213221 | 824 / 206 | 12 | [保真性](datasets/liu2023/GSE213221/保真性.csv) · [缺失模式](datasets/liu2023/GSE213221/缺失模式.csv) · [下游评估](datasets/liu2023/GSE213221/下游评估.csv) · [A2 Spearman](datasets/liu2023/GSE213221/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2023/GSE213221/联合UMAP.png) |
| GSE215213 | 957 / 241 | 15 | [保真性](datasets/liu2023/GSE215213/保真性.csv) · [缺失模式](datasets/liu2023/GSE215213/缺失模式.csv) · [下游评估](datasets/liu2023/GSE215213/下游评估.csv) · [A2 Spearman](datasets/liu2023/GSE215213/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2023/GSE215213/联合UMAP.png) |
| GSE215342 | 942 / 232 | 14 | [保真性](datasets/liu2023/GSE215342/保真性.csv) · [缺失模式](datasets/liu2023/GSE215342/缺失模式.csv) · [下游评估](datasets/liu2023/GSE215342/下游评估.csv) · [A2 Spearman](datasets/liu2023/GSE215342/A2天然区域Spearman.csv) | [联合 UMAP](datasets/liu2023/GSE215342/联合UMAP.png) |

## Tian2023

| 队列 | 真实训练 / 留出细胞 | 留出亚类 | 结果 | 图 |
| --- | ---: | ---: | --- | --- |
| 全量 | 6,054 / 1,523 | 73 | [保真性](datasets/tian2023/full/保真性.csv) · [缺失模式](datasets/tian2023/full/缺失模式.csv) · [下游评估](datasets/tian2023/full/下游评估.csv) · [A2 Spearman](datasets/tian2023/full/A2天然区域Spearman.csv) | [联合 UMAP](datasets/tian2023/full/联合UMAP.png) |
| GSE167119 | 1,659 / 418 | 39 | [保真性](datasets/tian2023/GSE167119/保真性.csv) · [缺失模式](datasets/tian2023/GSE167119/缺失模式.csv) · [下游评估](datasets/tian2023/GSE167119/下游评估.csv) · [A2 Spearman](datasets/tian2023/GSE167119/A2天然区域Spearman.csv) | [联合 UMAP](datasets/tian2023/GSE167119/联合UMAP.png) |
| GSE167577 | 1,910 / 480 | 55 | [保真性](datasets/tian2023/GSE167577/保真性.csv) · [缺失模式](datasets/tian2023/GSE167577/缺失模式.csv) · [下游评估](datasets/tian2023/GSE167577/下游评估.csv) · [A2 Spearman](datasets/tian2023/GSE167577/A2天然区域Spearman.csv) | [联合 UMAP](datasets/tian2023/GSE167577/联合UMAP.png) |
| GSE167978 | 2,183 / 548 | 54 | [保真性](datasets/tian2023/GSE167978/保真性.csv) · [缺失模式](datasets/tian2023/GSE167978/缺失模式.csv) · [下游评估](datasets/tian2023/GSE167978/下游评估.csv) · [A2 Spearman](datasets/tian2023/GSE167978/A2天然区域Spearman.csv) | [联合 UMAP](datasets/tian2023/GSE167978/联合UMAP.png) |

## 跨队列汇总与历史结果

- Liu2023 的 [整样本留出与细胞类型迁移](reports/liu2023_sample_holdout/README.md) 收录划分协议、等量合成与真实训练对照、图 5 输入核对和服务器版本。

- Liu2021、Liu2023、Tian2023 全量队列的 [计算效率方案与单卡实测](../docs/experiments/simDNAm_三数据集计算效率.md)、[训练汇总](reports/Figure6_simDNAm/三数据集训练汇总.csv) 和 [生成汇总](reports/Figure6_simDNAm/三数据集生成汇总.csv)。
- 统一评估源报告提供 [队列口径](reports/cross_dataset_20261129/队列.csv)、[保真性](reports/cross_dataset_20261129/保真性.csv)、[缺失模式](reports/cross_dataset_20261129/缺失模式.csv)、[下游评估](reports/cross_dataset_20261129/下游评估.csv)、[A2 天然区域 Spearman](reports/cross_dataset_20261129/A2天然区域Spearman.csv)、[联合 UMAP 合集](reports/cross_dataset_20261129/联合UMAP.pdf)和[运行协议](reports/cross_dataset_20261129/运行协议.json)。[阶段保真性](reports/cross_dataset_20261129/阶段保真性.csv)记录运行期间的阶段结果。
- [历史逐数据集表](逐数据集表/)含十组队列的 40 个已评分组合。[历史过滤记录](Subclass过滤汇总.json)记录训练亚类筛选情况。历史 A2 是复制区域对 Pearson，当前保真性表的 A2 是天然区域的距离分层共甲基化误差。

[评估与复现说明](../evaluate/README.md)
