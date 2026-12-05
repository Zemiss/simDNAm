# 数据与预处理

```bash
python -m data.prepare --dataset liu2023/full
python -m data.prepare --inputs data/raw/数据集/原始.h5ad --output outputs/preprocessing-natural/自定义数据集
python -m data.prepare --help
```

使用 simscDNAm 环境。默认输入是 Liu2023 五个原始 H5AD；本地原始数据位于 `data/raw/`，服务器位于项目允许的数据根目录。`--seed` 默认为 42，`--test-fraction` 默认为 0.2，非空输出目录拒绝覆盖。

按源数据集 × Subclass 分层划分训练和留出，剔除无标签及全缺失细胞。真实零和 NaN 保留，有限值须位于 0–1。两份矩阵保留原始天然区域及顺序，区域须非空且 ID 唯一。

输出为 `TrainingReal.h5ad`、`HeldoutReal.h5ad`、细胞清单和 `run_summary.json`。训练和生成使用天然区域轴，填补统计只使用训练数据。Liu2023 主队列的 22 个亚类划分在 `outputs/min10-natural/preprocessing/liu2023/full/`。

Liu2023 整样本留出使用原始 `obs['Sample']`。例如，以下命令完整留出 AUD-2 的 `10C_190411`（GSE215213），在其余样本中保留训练细胞不少于 10 个的亚类，并将规则同样应用于留出集。两份矩阵的 `obs['holdout_group']` 与细胞清单保存样本编号。

```bash
python -m data.prepare --dataset liu2023/holdout-10C_190411 \
  --holdout-key Sample --holdout-group 10C_190411
```

整样本验证需从这套 `TrainingReal.h5ad` 重训生成模型和基线。生成模板沿用同目录的 `HeldoutReal.h5ad`，仅使用亚类配额、细胞标识和区域轴。

`preprocessing.py` 实现划分与导出，`training.py` 实现分块输入和训练 Dataset，`evaluation.py` 实现评估预处理，`baseline.py` 实现基线共用读入和逐元素核对，`paths.py` 管理默认路径与服务器输出约束。原始数据不提交 Git。
