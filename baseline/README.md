# 基线训练与生成

各基线目录的 `inference.py` 独立运行，使用同一预处理训练集、目标 Subclass 配额和完整区域轴。

```bash
python -m baseline.FittedMarginal.inference --dataset liu2023/full
python -m baseline.Independent_ZOIB.inference --dataset liu2023/full
python -m baseline.PCA_GMM.inference --dataset liu2023/full
python -m baseline.simATAC.inference --dataset liu2023/full
python -m baseline.simCAS.inference --dataset liu2023/full
python -m baseline.Standard_VAE.inference --dataset liu2023/full --device cuda:0
python -m baseline.Standard_Latent_Diffusion.inference --dataset liu2023/full --device cuda:0
```

各入口支持 `--training`、`--target`、`--output` 和 `--seed`，使用 `--help` 查看全部参数。默认结果写入 `outputs/baseline-natural/<数据集>/<基线>/`。模块导入和帮助命令不会开始训练或安装依赖。

| 基线 | 依赖与方法 |
|---|---|
| FittedMarginal | Python；零、一和 Beta 混合边缘分布，保留观测率与 NaN |
| Independent ZOIB | 按 Subclass 逐区域拟合零一膨胀 Beta 分布。[Notebook](Independent_ZOIB/model.ipynb) |
| PCA-GMM | 在训练集拟合共同的 PCA，再按 Subclass 拟合高斯混合模型。[Notebook](PCA_GMM/model.ipynb) |
| simATAC | R、Rscript 和官方 simATAC；训练中位数填补，保留原小类型估计回退；独立 R 库路径为 `baseline/simATAC/.runtime/r_library` |
| simCAS | 官方源码放入 `baseline/simCAS/vendor/`，另需 rpy2 和 R4；使用环境变量 `R_HOME` 指定 R 运行时，未设置时沿用服务器默认路径 |
| Standard VAE | 按 Subclass 条件生成全区域矩阵。[Notebook](Standard_VAE/model.ipynb) |
| Standard Latent Diffusion | 在条件 VAE 的潜空间拟合去噪模型，采样后用同一解码器恢复完整区域轴。[Notebook](Standard_Latent_Diffusion/model.ipynb) |

各模型沿用输入训练矩阵的区域轴，新输入使用天然区域。默认评估中的 simATAC 和 simCAS 使用原生计数或分数。

Independent ZOIB、PCA-GMM、Standard VAE 和 Standard Latent Diffusion 使用相同的训练中位数填补缓存，生成后仅裁剪到 0–1，并写出 `data.h5ad` 和 `clipping.json`。复现 Liu2023 `min10-natural` 划分时，传入对应的 `--training` 与 `--target`。正式评分使用 `evaluate/任务一/benchmark/evaluate.py --mode full`。

FittedMarginal、simATAC 和 simCAS 支持 `--reference 已有结果.h5ad` 进行逐元素核对。重放历史中间结果时，同时提供 `--replay-root 历史根目录` 和 `--reference`。
