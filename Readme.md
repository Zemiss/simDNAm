# simDNAm · 单细胞 DNA 甲基化模拟

[KDD 2027 AI for Sciences 英文稿](KDD/main.pdf) · [LaTeX 源码](KDD/main.tex) · [新增实验与复现](experiments/kdd/README.md) · [内部评审和限制](KDD/评审记录.md)

[历史 ICML 稿](docs/icml2027_submission/simDNAm.pdf) · [旧版 LaTeX 源码](docs/icml2027_submission/source/main.tex) · [模型流程图](docs/icml2027_submission/source/fig_model_refined.svg) · [数据划分](data/Study_Splits.zip) · [实验说明](experiments/README.md)

simDNAm 联合生成每个细胞的观测掩码与甲基化比例。模型按细胞亚类从条件高斯先验采样，用四状态解码器区分缺失、精确的 0、精确的 1 和区间内数值，再用秩 32 的 Copula 描述窗口间的相关性。DiT 潜扩散先验用于对照。

![simDNAm 编码、亚类先验拟合与生成流程](docs/icml2027_submission/source/fig_model_refined.svg)

## 论文结果

| 实验 | 结果 |
| --- | --- |
| 原生覆盖率下的生成保真性 | [五个划分的全窗口指标](outputs/reports/simdnam_gaussian_benchmark/全窗口保真性.csv) |
| 同一掩码下的端点与边缘分布 | [同掩码比较](experiments/matched_mask/results/endpoint.csv) |
| 观测覆盖率与甲基化的关联 | [主划分三种子](experiments/association/results/primary/core_joint.csv) · [分组基线](experiments/grouped_zoib_copula/results/summary.csv) |
| 潜变量、端点质量与 Copula 消融 | [配对重建](outputs/reports/liu2023_v1_latent_ablation/AB配对汇总.csv) · [生成消融](outputs/reports/liu2023_v1_latent_ablation/三种子汇总.csv) · [高斯模型组件消融](outputs/reports/simdnam_gaussian_benchmark/Gaussian组件消融.csv) |
| 细胞缺失率和短程相关 | [分组掩码](outputs/reports/缺失率量化/mask.csv.gz) · [真实数据的距离曲线](outputs/reports/真实短程共甲基化/四窗距离曲线.csv) |
| 单窗口差异甲基化检验 | [固定数值改变掩码](outputs/reports/缺失率量化/detection.csv.gz) · [原生输出](outputs/reports/simdnam_gaussian_benchmark/有界注入汇总.csv) · [样本量曲线](outputs/reports/simdnam_gaussian_benchmark/样本量曲线.csv) |

生成消融中的 C、D、E、F 分别表示 DiT、条件高斯、固定全局潜变量均值和无潜变量重训。种子 42、43、44 对应固定权重下的三次生成。五个留出划分均在开发阶段查看过，三个生成种子只反映采样波动。

## 环境与离线核对

以下命令默认从仓库根目录运行。已有 `simscDNAm` 环境可跳过创建步骤。Notebook 使用同名 Python 内核。

```bash
conda create -n simscDNAm python=3.11 pip
conda activate simscDNAm
python -m pip install -r requirements.txt
```

安装依赖后，以下核对无需原始 H5AD 或 GPU。

```bash
python -m pytest -q checks
python experiments/matched_mask/verify_fairness.py
python -m zipfile -e outputs/reports/simdnam_gaussian_benchmark/Source_Data_Gaussian.zip outputs/gaussian_check
python outputs/gaussian_check/collect.py outputs/gaussian_check
```

同掩码核对覆盖 15 行汇总和 525 行亚类记录。最后两条命令从[归档源数据](outputs/reports/simdnam_gaussian_benchmark/Source_Data_Gaussian.zip)重算六张表，写入 `outputs/gaussian_check/deliverables/`。可与[随稿汇总](outputs/reports/simdnam_gaussian_benchmark/)逐表比较。

在本地分别运行[缺失率量化与检出](notebooks/缺失率量化与检出.ipynb)和[真实短程共甲基化](notebooks/真实短程共甲基化.ipynb)，可核对掩码、检出与空间相关结果。逐细胞损失表中的编号已匿名化，保留配对关系。

## 从矩阵复现实验

仓库未附原始 H5AD、完整历史权重和校验矩阵。[划分包](data/Study_Splits.zip)提供细胞匹配哈希与天然窗口顺序，涵盖 Liu2023 细胞留出、10C 和 12B 整样本留出、Liu2021 与 Tian2023。各数据集的 GEO 登录号见[论文附录](docs/icml2027_submission/source/main.tex)。

矩阵按细胞 × 10 kb 窗口排列，`obs["Subclass"]` 保存亚类。缺失记为 NaN，保留真实零值。每个划分的训练、留出和生成矩阵使用相同的窗口名称与顺序。小鼠有 272,544 个窗口，人类有 308,814 个窗口。

### Liu2023 细胞留出示例

1. 将五个来源的文件放在 `data/raw/Liu-2023_nature/<GSE编号>/<GSE编号>.h5ad`。运行 `python -m data.prepare --dataset liu2023/full`，来源列表见[预处理入口](data/prepare.py)。
2. 运行[亚类过滤](notebooks/训练Subclass最少10.ipynb)，保留训练细胞至少 10 个的亚类。检查 `outputs/min10-natural/preprocessing/liu2023/full/` 下的 `TrainingReal.h5ad` 和 `HeldoutReal.h5ad`，论文主划分分别有 4,675 和 1,169 个细胞。
3. 使用支持 CUDA 的 PyTorch 运行[训练](simDNAm/训练.ipynb)。该入口加载[模型定义](simDNAm/模型.ipynb)，训练 VAE、DiT 和 Copula。默认重训目录为 `outputs/simDNAm/liu2023/natural-retrained/`，请保留其中的 `work/` 缓存。
4. 在[条件高斯生成](simDNAm/条件高斯生成.ipynb)中将 `weights_dir` 指向上一步的重训目录。默认值指向历史消融记录 `v1-diagnostic-20261215/C`。新生成的矩阵默认写到 `outputs/simDNAm/gaussian/liu2023/42_Gaussian.h5ad`。
5. [DiT 生成](simDNAm/生成.ipynb)需同步设置 `weights_dir` 和 `output_file`。[潜变量诊断消融](simDNAm/潜变量诊断消融.ipynb)还会读取历史发布矩阵及权重，离线核对可直接使用上表的归档结果。

两项统计基线均需指定过滤后的训练集与留出集。

```bash
python -m baseline.Independent_ZOIB.inference --training outputs/min10-natural/preprocessing/liu2023/full/TrainingReal.h5ad --target outputs/min10-natural/preprocessing/liu2023/full/HeldoutReal.h5ad
python -m baseline.PCA_GMM.inference --training outputs/min10-natural/preprocessing/liu2023/full/TrainingReal.h5ad --target outputs/min10-natural/preprocessing/liu2023/full/HeldoutReal.h5ad
```

### 使用新矩阵评估

复制[保真性输入模板](outputs/reports/simdnam_gaussian_benchmark/inputs.json)和[检出输入模板](outputs/reports/simdnam_gaussian_benchmark/detection_inputs.json)到 `outputs/`，保留文件名。将 `Liu2023-cell` 各项改为新矩阵相对仓库根目录的路径，包含训练参照、真实留出和四个生成方法。两项基线的默认结果位于 `outputs/baseline-natural/liu2023/full/<方法名>/data.h5ad`。

```bash
python -m evaluate.任务二.gaussian_validation --inputs outputs/inputs.json --output outputs/evaluation --scenario Liu2023-cell --stage fidelity
python -m evaluate.任务二.benchmark_detection --inputs outputs/detection_inputs.json --output outputs/detection_final --scenario Liu2023-cell
```

分组 ZOIB–Copula、同掩码比较和覆盖率关联分析的生成顺序、输入与复核步骤见[实验说明](experiments/README.md)。

## 编译论文与重绘插图

KDD 2027 稿的复算和编译见 [KDD 交付说明](KDD/README.md)。以下命令仅用于还原 ICML 历史版本。

[源码目录](docs/icml2027_submission/source/)已附四幅插图的 PDF 与 SVG。安装含 `latexmk` 和 `pdflatex` 的 TeX 发行版后即可编译，输出为 `build/main.pdf`。

```bash
cd docs/icml2027_submission/source
latexmk -pdf -outdir=build main.tex
```

如需重绘，在同一目录运行以下命令。新图写入 `build/figures/`，编译仍使用随稿 PDF。

```bash
python plot_model_refined.py
python plot_fidelity.py
python draw_association.py figure_data/association build/figures
python plot_generation.py
```
