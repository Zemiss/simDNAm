# simDNAm

simDNAm 使用 **Perceiver VAE、两层 adaLN-Zero DiT、50 步 DDIM 和低秩 Gaussian Copula 四状态联合解码**。每一步 DDIM 调用 DiT 预测去噪速度。输入使用反转值 (Y=1-X) 和观测掩码，结果保留缺失值和精确的 0、1。Liu2023 版本使用 8 个 64 维潜 token、32 维 Copula 载荷和 1.5 的载荷强度。

| 文件 | 用途 |
|---|---|
| [模型.ipynb](模型.ipynb) | Perceiver、DiT、DDIM 和四状态 Copula 联合采样的共享实现 |
| [训练.ipynb](训练.ipynb) | 依次训练 VAE、DiT 潜扩散和 Copula，并在内部验证集选择载荷强度 |
| [生成.ipynb](生成.ipynb) | 用保存的权重和所需的 Subclass 配额生成甲基化矩阵 |
| [DiT对照.ipynb](DiT对照.ipynb) | 用同一套下游权重和 50 步 DDIM 对比两种去噪器 |

## 用已有权重生成

在仓库目录或本目录打开 [生成.ipynb](生成.ipynb)，使用 `simscDNAm` 环境，按顺序运行。检查点和评估使用的发布矩阵位于 `simDNAm/liu2023/natural/`，共 272,544 个天然窗口。该矩阵保留既有发布值，检查点仅裁剪区域相关参数。默认复跑生成到同目录下的 `generated/`。

| 内容 | 默认位置（相对于输出根目录） |
|---|---|
| VAE 和 DiT 检查点 | `simDNAm/liu2023/natural/` 下的 `四状态VAE.pt`、`DiT潜扩散.pt` |
| Copula 载荷和强度 | `simDNAm/liu2023/natural/` 下的 `低秩载荷.pt`、`联合解码选模.json` |
| 发布矩阵 | `simDNAm/liu2023/natural/simDNAm.h5ad` |

`template_path` 默认使用 `min10-natural/preprocessing/liu2023/full/HeldoutReal.h5ad` 提供细胞 ID、`Subclass` 顺序和区域元数据，也可指定自己的 H5AD。模板需要使用训练时已有的亚类和相同的天然区域名称及顺序。生成入口从 `region_axis_path` 检查区域轴，甲基化数值由模型采样。

## 重训 Liu2023 版本

在服务器的 `simscDNAm` CUDA 内核运行 [训练.ipynb](训练.ipynb)。默认从天然区域的训练 H5AD 构建内部划分和选模参照，根据[固定天然区域对](内部固定区域对.csv)选择 Copula 强度。结果写到 `simDNAm/liu2023/natural-retrained/`。生成时将 `weights_dir` 指向该目录并使用匹配的区域轴。
