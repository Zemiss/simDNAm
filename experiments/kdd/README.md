# KDD 2027 实验复现

[进度记录](进度.md) · [论文与编译](../../KDD/README.md) · [原始结果](results/) · [汇总](summary/) · [数据输入清单](../../outputs/reports/simdnam_gaussian_benchmark/inputs.json)

## 无需原始细胞的复算

在仓库根目录执行。环境为 simscDNAm。分析读取已经保存的逐次实验记录、分亚类统计、距离曲线和计时，再生成 CSV、LaTeX 表格和矢量图。图表生成不访问服务器。

```bash
conda activate simscDNAm
python experiments/kdd/analysis.py
python experiments/kdd/plot.py
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error KDD/main.tex
python experiments/kdd/verify.py
```

本地核验使用 Python 3.11.15、NumPy 1.26.4、pandas 2.3.3、Matplotlib 3.9.1、SciPy、TeX Live 2025 和 Poppler。verify.py 将有界干预的解析均值与方差法同直接修改矩阵再调用 SciPy Welch 检验对照，并核查每次检出数、FDR、距离指标、引文、图表和页数。

## 从原始输入重跑

Linux 和 CUDA，仓库根目录执行 `bash experiments/kdd/reproduce.sh`。该文件列出所有任务，可逐条运行。默认逐项串行，只需一张显存足够的卡。服务器使用 Python 3.11.15、PyTorch 2.13.0.dev20260511+cu132、NumPy 1.26.4、SciPy 1.13.0、pandas 2.2.2、anndata 0.10.7、scikit-learn 1.3.2、h5py 3.11.0、Numba 0.59.1。原测试分配多张 GPU，尺度序列均在同一张 RTX PRO 5000 72 GB 上按次序运行。神经训练和分解在不同 GPU 上可能有小的数值差异。

- `KDD_ROOT` 表示数据清单里 `outputs/` 的实际目录。服务器默认为 `~/data/xb/outputs/simscDNAm`。KDD_RUN 为独立运行目录名，复现脚本默认 `kdd27_reproduction`。本轮输出是 `kdd27_dec19`，含完整生成矩阵和载荷。请用新运行目录复算，避免覆盖原始结果。
- 需要五个划分的真实训练与留出 H5AD，清单中各划分的条件高斯、DiT、Independent ZOIB 和 PCA-GMM 矩阵。输入检查包括区域轴、细胞 ID 和标签配额。整样本检查还包括 holdout_group。具体划分见 [Study_Splits.zip](../../data/Study_Splits.zip)。训练和旧生成入口见[仓库说明](../../Readme.md)。
- 用于复用种子 42 的目录为 `simDNAm/ablation/liu2023/natural/v1-diagnostic-20261215/C`，相对 KDD_ROOT。需要四状态VAE.pt、work/values.float32.npy、work/input_cell_audit.csv。训练表是 TrainingReal.h5ad 的原始值缓存。模型训练定义取自[训练 Notebook](../../simDNAm/训练.ipynb)，种子 42 使用 paired_decoder_training=True。训练 43、44 固定内部分割，只改变优化、初始化和因子随机性。所有主机制比较生成种子均为 42。
- 计数补充实验需要 `KDD_COUNTS`，默认 `~/data/xb/simscDNAm/Liu2021_methylVI/Liu2021_batch.h5mu`。仅使用 mCG 的 mc 和 cov。它不能替代 10 kb 训练矩阵。无此文件时可单独运行其他命令，不能声称重现了计数对照。
- 主模型 notebook 定义以标签或 AST 读取，不会执行示例训练。额外拟合复用 [archived_components.py](../grouped_zoib_copula/archived_components.py)。服务器本次将工作区代码打成只读快照运行，因 ZIP 内模块无法写入 Numba 磁盘缓存，快照中禁用该缓存。训练脚本把本次所有写入限定在输出目录，检查点和生成矩阵不会包含在离线材料内。
- 重跑完成后将 `KDD_RESULTS` 指向新的原始结果目录即可复算，或只把其中各子目录的 csv、json、csv.gz 取回到独立本地目录再设置该变量。分析会更新本地 summary、KDD/tables 和 KDD/figures。原始 H5AD、H5MU 和权重不随稿公开。

## 文件与口径

| 文件 | 内容 |
|---|---|
| [main.csv](summary/main.csv) | 五划分、原始及加掩码基线、条件高斯和 DiT。论文显示 common，wd 为各方法自己的可观测支持。 |
| [distance.csv](summary/distance.csv) | 六个距离段原始 Pearson 相关。A2 先减远距参照再求误差，raw 直接比较六段。两者在论文中乘一千。 |
| [mechanism.csv](summary/mechanism.csv) | 2×2 主对照及仅 SVD、无端点等扩展。逐种子结果见 [metrics.csv](results/Liu2023-cell_mechanism/metrics.csv)。 |
| [秩扫描](results/Liu2023-cell_rank/metrics.csv) 与 [time.csv](summary/time.csv) | 秩扫描冻结 VAE，复用残差。规模实验重训各前缀，含生成 1169 行的时间。RSS 是进程生存期峰值，GPU 为 PyTorch 分配峰值。 |
| [curves.csv](summary/curves.csv)、[errors.csv](summary/errors.csv)、[n80.csv](summary/n80.csv) | 原始网格。先按每个亚类、n 和正效应取 40 次均值，再计算绝对误差。零效应的功效、无法插值的 n80 保持空值。FDR 用每次错误发现比例的平均。 |
| [fine.csv](summary/fine.csv)、[decision.csv](summary/decision.csv)、[fine_crossing.csv](summary/fine_crossing.csv) | 0.6 SD，70 到 90，步长 5，另做 100 次重复。先按亚类等权平均，再插值，bias 为生成值减真实值。每次按重复编号配对重抽，2,000 次均能插值才报告区间。与粗网格逐亚类计算后取平均绝对误差的定义不同。 |
| [controls.csv](summary/controls.csv)、[pattern.csv](summary/pattern.csv) | 重抽训练池、逐窗置换、局部四位掩码内置换。shift 为 0.6 SD、80 个细胞的功效差，avg_shift 为全部 15 个有效应条件的等权平均差，单位均为百分点。 |
| [paired.csv](summary/paired.csv)、[common.csv](summary/common.csv) | 固定矩阵配对重抽 2000 次的分位区间、共同亚类的功效误差。 |
| [区域机制实验设计](区域机制协议.md) | 正文图 4、附录表 12 和表 13。与主功效曲线的 4,000 区域区分。 |
| [首轮](summary/region_summary.csv)、[第二轮](summary/fresh_summary.csv)、[配对比较](summary/fresh_pairs.csv) | 两次区域干预，对比整段和逐窗置换，第二轮含协变量调整。 |
| [计数对照](summary/counts.csv) | 2,500 个预选 mCG 基因，覆盖感知 Beta-binomial 与四状态生成。 |

N42、N43、N44 是三个训练种子下的神经模型。NoCop 与 SVD 无数字后缀时表示训练种子 42，Stat 表示固定统计边际加 Copula，StatInd 关闭其残差相关。ZOIBM / PCAM 为训练掩码对照。Liu23 是 Liu2023 细胞留出。原始表的 power、fdr 为 0 至 1，误差表为百分点。重复池、置换和补充种子保存在独立文件中，分析时会先比对已重复的原始记录再去重。分析结果不是供体层次的置信区间。