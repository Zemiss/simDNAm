# ICML 联合分布实验

以下三项实验共用五个划分的[输入清单](../outputs/reports/simdnam_gaussian_benchmark/inputs.json)。表中的链接指向最终稿对应的汇总结果，可直接查看。

| 实验 | 结果与读法 |
| --- | --- |
| 覆盖与甲基化的关联 | [主划分三种子](association/results/primary/core_joint.csv)及[种子范围](association/results/primary/macro_three_seed_range.csv)比较 K8、GZC 和 simDNAm。[五划分单种子](association/results/archived/core_joint.csv)只比较 K8 和 simDNAm，另见[跨划分均值](association/results/archived/macro_splits.csv)和[缺失率偏移下界](association/results/archived/shift_summary.csv)。 |
| 分组 ZOIB 与 Copula | Liu2023 细胞划分的[逐种子指标](grouped_zoib_copula/results/all_seed_metrics.csv)与[均值和样本标准差](grouped_zoib_copula/results/summary.csv)。D 是条件高斯 simDNAm，F 是去掉潜变量后重新训练的模型。ZOIB 为独立基线，GZC 加入分组掩码和秩 32 的 Copula。 |
| 相同观测掩码 | [端点与边缘分布](matched_mask/results/endpoint.csv)及[亚类明细](matched_mask/results/subclass.csv)。将 simDNAm 的掩码施加于独立 ZOIB 的完整输出，比较共同可评价窗口。全局端点误差按观测条目汇总，逐窗端点误差先在各亚类内平均窗口，再按留出细胞数加权。 |

K8 将每个亚类的训练细胞按缺失率分成至多八个等频组。每个合成细胞按组频率抽取一组，再按组内各窗口的缺失概率独立生成掩码，施加于独立 ZOIB 的数值。主划分的 K8 与 GZC 共用同一掩码。三个种子反映固定拟合下的抽样波动。

关联实验按 1 Mb 基因组块划分两组窗口，在一组计算细胞缺失率，在另一组计算观测均值、精确零和精确一的比例，再交换方向。`rho` 是 Spearman 相关的绝对误差，`curve` 是按训练集覆盖率四分位分组的均值绝对误差，单位为百分点。`min_n` 指相关计算或每个分组要求的最少细胞数。`macro_three` 在所有比较方法和种子的共同支持上等权平均三项误差。

## 复现

从仓库根目录运行，使用安装了 [requirements.txt](../requirements.txt) 的 `simscDNAm` 环境，Python 3.11。无需原始矩阵即可核对同掩码实验的 15 行结果和 525 行亚类记录。

```bash
python experiments/matched_mask/verify_fairness.py
```

完整复现需要自行准备训练、留出和合成 H5AD。清单中路径相对仓库根目录，也可以用 `--inputs` 指向自己的清单。矩阵使用相同顺序的天然窗口，缺失为 NaN，亚类存放在 `obs['Subclass']`。关联实验读取稠密矩阵。Liu2023 主划分的 `42_D.h5ad` 同目录还需有 42、43、44 三个种子对应的 `*_D.h5ad` 和 `*_F.h5ad`。

```bash
python experiments/grouped_zoib_copula/generate.py
python experiments/grouped_zoib_copula/score.py
python experiments/association/association.py --stage primary
python experiments/association/association.py --stage archived
python experiments/matched_mask/fairness.py
python experiments/matched_mask/verify_fairness.py --root outputs/icml_runs/matched_mask
```

运行结果默认写到 `outputs/icml_runs/`，服务器上的矩阵和运行结果由 [data.paths](../data/paths.py) 映射至独立输出根目录。分组基线生成需要 CUDA，评分会同时加载训练、留出和 12 份生成矩阵，并与[分组掩码汇总](../outputs/reports/缺失率量化/mask.csv.gz)核对。

主划分关联分析读取生成步骤写入的 `grouped/Liu2023-cell/`。更换分组基线目录时，生成和评分使用相同的 `--out`，主划分关联用 `--baseline` 指向同一目录。五划分关联与同掩码实验可单独运行。更换输入时请使用新目录，关联实验用 `--output`，同掩码实验用 `--out`。
