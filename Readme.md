# 单细胞 DNA 甲基化模拟

项目包括 [simscDNAm](model/README.md) 和 [simDNAm](simDNAm/README.md) 两个生成模型，以及七种对照基线。simscDNAm 使用双头条件 VAE 与潜扩散，simDNAm 使用 Perceiver VAE、DiT 条件潜扩散、DDIM 采样和低秩 Copula。

## 目录

| 目录 | 职责与入口 |
|---|---|
| `data/` | [prepare.py](data/prepare.py)：共用质控和天然区域上的训练／留出划分。`training.py`、`evaluation.py`、`baseline.py` 实现数据读取与预处理 |
| `model/src/` | 双头模型、训练、生成、缺失掩码和旧版对齐模型兼容 |
| `model/script/` | [train.py](model/script/train.py)、[inference.py](model/script/inference.py)：训练和独立推理命令行入口 |
| `simDNAm/` | 四状态 Perceiver 模型、训练和生成 Notebook |
| `baseline/` | FittedMarginal、Independent ZOIB、PCA-GMM、simATAC、simCAS、Standard VAE、Standard Latent Diffusion |
| `evaluate/任务一/` | 生成保真性评估，包括 [A1 边缘分布](evaluate/任务一/A1/evaluate.py)、[A2 共甲基化](evaluate/任务一/A2/evaluate.py)、[A3 群体结构](evaluate/任务一/A3/evaluate.py)和[联合评估](evaluate/任务一/benchmark/evaluate.py) |
| `evaluate/任务二/` | [下游分析](evaluate/任务二/evaluate.py)，包括无监督聚类、差异甲基化识别和细胞类型识别 |
| `evaluate/任务三/` | 计算效率与可扩展性，包括图 6 的训练、[生成](evaluate/任务三/simdnam.py)、低秩 Copula 和保真性对照 |
| `outputs/` | [核心实验结果](outputs/README.md)，含汇总表、主图和作图源数据 |

## 安装与运行

在仓库根目录执行，使用 conda 环境 `simscDNAm`：

```bash
conda activate simscDNAm
python -m pip install -r requirements.txt

python -m data.prepare --dataset liu2023/full
python -m model.script.train --dataset liu2023/full

python -m baseline.FittedMarginal.inference --dataset liu2023/full
python -m baseline.simATAC.inference --dataset liu2023/full
python -m baseline.simCAS.inference --dataset liu2023/full
python -m baseline.Independent_ZOIB.inference --dataset liu2023/full
python -m baseline.PCA_GMM.inference --dataset liu2023/full
python -m baseline.Standard_VAE.inference --dataset liu2023/full --device cuda:0
python -m baseline.Standard_Latent_Diffusion.inference --dataset liu2023/full --device cuda:0

python -m evaluate.任务一.A1.evaluate --config evaluate/config.yaml
python -m evaluate.任务一.A2.evaluate --config evaluate/config.yaml
python -m evaluate.任务一.A3.evaluate --config evaluate/config.yaml
```

1. `data.prepare` 默认读取 Liu2023 的五个原始 H5AD；其他数据使用 `--inputs 文件1.h5ad 文件2.h5ad`，输出通过 `--output` 指定。
2. 训练和各基线默认读取 `outputs/preprocessing-natural/<数据集>/` 的共用输入。可用 `--training` 和 `--target` 指定实际路径，各命令的 `--help` 列出支持项。
3. 已有完整训练目录时，运行 `python -m model.script.inference --trained-run 训练目录 --training 原训练.h5ad --target 目标.h5ad --output 新输出目录`。使用 `--device cpu` 或 `--device cuda:0` 选择设备。
4. simDNAm 通过 [生成 Notebook](simDNAm/生成.ipynb) 生成。对照评估使用 [本地配置](evaluate/config.yaml) 或 [服务器配置](evaluate/config.server.yaml)。用已有发布矩阵可复现默认配置，也可将路径改为本轮生成结果。

各命令的 `--help` 列出输入、输出和设备参数。四个 Notebook 基线由 Python 入口加载各自目录内的模型定义。

## 数据与输出

原始矩阵为细胞 × 区域，须有真实 `obs['Subclass']`；NaN 表示缺失，0 为真实零值。本地原始数据放在 `data/raw/`，运行结果写入 `outputs/`。

服务器代码位于 `/home/sccasimp/program/xb/simscDNAm/`；原始数据从 `/home/sccasimp/data/xb/simscDNAm/` 读取，产物只写入 `/home/sccasimp/data/xb/outputs/simscDNAm/`。大矩阵、权重和缓存不提交 Git。基线额外依赖见 [baseline/README.md](baseline/README.md)。

## 评估口径

| 实验 | 定义 |
|---|---|
| A1 | 自然区域按真实类型比例加权的 1-WD、类型细胞均值 MSE、区域均值 Pearson |
| A2 | 距离分层共甲基化误差。完整模式额外输出分层曲线和天然区域 Spearman 辅助统计 |
| A3 | 真实训练参照 ANOVA 选最多 50000 个自然区域、PCA 最多 50 维、30近邻 miLISI；按类型中位数等权平均 |

A1–A3 都使用天然区域。预处理直接保留天然区域轴，评估要求各输入的区域名称和顺序逐列一致。图中文字使用英文。运行方式见[评估说明](evaluate/README.md)。

已发布表中的旧版 simscDNAm 使用内部 fit 真实值做联合秩映射，会改变生成排序与几何。simATAC、simCAS 保留原生计数或分数，可能超出 0–1；当前比较存在数值域差异。多轮查看的留出结果属于探索性验证。

逐数据集实验按真实训练集的 Subclass 频数过滤训练和测试，保留训练细胞不少于 10 个的类别。A3 选区和 PCA 从过滤后的真实训练集拟合。[过滤数据](notebooks/训练Subclass最少10.ipynb)后运行各模型，再执行 `python -m evaluate.任务一.benchmark.evaluate --mode full`。九种方法的默认对照队列为 Liu2023 全量。

[结果索引](outputs/README.md)列出 Liu2023 保真性、下游任务、消融与效率结果，并提供十组历史逐数据集汇总。

内部选模默认使用 30 近邻。内部验证的真实与合成细胞合计不足 31 个时，近邻数改为真实验证细胞数减 1，最低为 1。正式测试的 A3 仍使用 30 近邻。
