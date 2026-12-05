# Liu2023 模拟评估 2.0

从仓库根目录，在 `simscDNAm` 环境运行。默认训练参照和留出数据取自 `min10-natural`，本地配置使用同一目录结构。两个配置中的相对路径均以 YAML 所在目录为起点。

```sh
python -m evaluate.任务一.benchmark.evaluate --mode full
python -m evaluate.任务一.benchmark.evaluate --mode quick
python -m evaluate.任务一.benchmark.missingness
python -m evaluate.任务二.evaluate
python -m evaluate.任务三.evaluate --device cuda:1 --epoch-budget 1
```

主队列沿用正式划分和训练每类至少 10 个细胞的过滤规则。真实训练 4,675 个细胞，真实留出和每种合成数据均为 1,169 个细胞、22 个 Subclass。所有默认输入均为 272,544 个天然区域，区域名称和顺序必须逐列一致。完整、快速和下游评估共用配置中的 simscDNAm、simDNAm 和七种基线。旧方法的天然区域版位于 `liu2023-natural-release/baselines/`。基线说明见 [baseline/README.md](../baseline/README.md)。

## 任务一（分布保真性）

完整模式的 `benchmark/full/summary.csv` 使用以下六个指标。前三项先在各亚类内计算，再按真实留出的亚类比例加权。快速模式在 `benchmark/quick/summary.csv` 写出后三项。

| 指标 | 含义 | 趋势 |
| --- | --- | --- |
| 边缘分布距离（1-WD） | 各天然区域真实与合成观测值的 1-Wasserstein 距离 | 越低越接近 |
| 亚类均值误差（MSE） | 各亚类平均甲基化水平的平方差 | 越低越接近 |
| 区域均值相关（Pearson） | 各亚类内，真实与合成的区域平均甲基化谱之间的 Pearson 相关 | 越高越一致 |
| 端点比例误差 | 精确 0 和 1 的占比绝对差之和（百分点） | 越低越接近 |
| 距离分层共甲基化误差 | 基因组距离分层后，共甲基化曲线的平均绝对差 | 越低越接近 |
| 细胞混合度（miLISI） | PCA 邻域中真实与合成来源的混合程度，按亚类等权汇总 | 1 表示单一来源，2 表示两种来源均衡 |

完整模式输出两种图，各存 PNG 和 PDF。主配置的 `distribution_plot_methods` 指定论文比较的八种方法（四列两行），得分表覆盖全部九种。自定义配置省略该字段时展示所有输入方法。

- **边缘分布**在文献指定的天然窗口内，按细胞类型叠加真实留出与各方法的合成分布。主配置使用包含 Rasgrf2 相关 DMR 的 10 kb 窗口，分别展示 L2/3 IT 和 L6 CT。每个方法一个面板，最多四列；30 个等宽箱按该组全部有限值归一化。图位于 `marginal/figures/marginal_distribution`。[Liu 等，Nature，2023，图 3e](https://www.nature.com/articles/s41586-023-06805-y/figures/3)
- **联合 UMAP**在真实训练参照拟合的 50 维 PCA 空间中，逐方法将全部参评真实和合成细胞联合拟合。主配置使用欧氏距离、30 个近邻、最小距离 0.30 和种子 2022。图位于 `cell_mixing/figures/joint_umap`，miLISI 取自 PCA 空间的 30 近邻。

**端点比例误差（Endpoint Inflation Error）**是合成与真实留出数据在精确值 0、1 处的占比绝对差之和，单位为百分点，越小越好。在各自入选的评估细胞和自然区域中合并全部有限观测计算，排除复制区域。直接比较原始值。如果任一数据没有有限观测，该指标为空。完整模式也在 `marginal/marginal_summary.csv` 中写出该指标。

**距离分层共甲基化误差**在完整和快速模式采用同一口径，使用真实训练细胞最多、且真实留出至少有 100 个细胞的前三个 Subclass。每个亚类先从真实训练集按来源留出等量对照，用其余训练细胞筛选覆盖率至少 50% 且有变异的常染色体天然 10 kb 窗口。按同染色体距离 10、20–50、60–100、110–500、510–2,000 kb 和 5–10 Mb 分层，每层抽取最多 3,000 对。`a2_excluded_pairs_csv` 指定模型内部选模用过的区域对，评估时排除。

逐对用至少 30 个共同观测细胞计算带符号的 Pearson。各方法和真实对照共用有效区域对，每层至少保留 300 对。各近距层的平均 Pearson 减去该数据自身 5–10 Mb 层的均值，再计算合成与真实留出之间的绝对差，按距离层和 Subclass 等权平均，越低越好。`run_summary.json` 记录有效亚类、分层相关、独立真实分样与保留缺失位置的逐列打乱对照。没有可评分亚类时，该项得分为空。

整样本留出的训练来源与留出来源分离时，在该次评估配置中设置 `a2_match_source: false`。这时同亚类的等量真实对照从外层训练集抽取，选区仍使用训练集中剩余的细胞。输出记录各亚类真实对照的来源配额。

完整模式将共甲基化得分、各距离层的曲线数据和天然区域 Spearman 辅助统计写入 `comethylation/`。

**缺失模式保真性**使用各方法的全量发布矩阵。每种合成数据须与真实留出具有相同的 Subclass 配额和天然窗口轴。矩阵中的 NaN 计为缺失，精确 0 计为有效观测。先计算每个细胞在所有窗口上的缺失比例，报告该分布与真实留出的 1-Wasserstein 距离。再逐窗口比较该窗口在所有细胞中的缺失比例，报告平均绝对误差与 Spearman 相关。两种误差的单位为百分点。窗口缺失率恒定时，Spearman 相关留空。

缺失评估写入 `benchmark/missingness/`，包括 `summary.csv`、逐细胞缺失窗口数、逐窗口缺失细胞数和输入协议。

## 任务二（下游分析）

### 无监督聚类

用真实训练数据选覆盖率至少 10% 的高方差天然区域，最多 10,000 个。真实留出和各合成数据独立做中位数填补、观测标准差缩放、50 维 PCA、加权 30 近邻图及 Leiden 聚类。Leiden 使用模块度和分辨率 1.0，运行三个种子。Subclass 标签只用于评分，主指标为三个种子的平均 ARI。[Liu 等，Nature，2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10719113/)

### 已知真值的差异甲基化识别

选取真实留出细胞数最多、且各数据集均至少有 40 个细胞的前三个 Subclass。同一亚类内按各背景共有的细胞数取样，尽量等量分成处理组和对照组，有来源信息时在来源内分组。每个亚类随机抽取最多 10,000 个天然窗口，保留所有数据集和五次分组均可检验的窗口。每组、每窗口至少需要 10 个有限观测。

每次从共同窗口中随机选约 5% 作为真值，使用相同的位置和方向，在处理组注入 0.3、0.6 或 1.0 个观测标准差的均值偏移。各背景使用该窗口两组合并的注入前标准差，保留各组方差和缺失位置。效应以标准差为单位，适用于使用原生计数或分数的基线。另跑零注入对照。对每个窗口做双侧 Welch 检验，在共同窗口中做 BH 校正，使用 `q ≤ 0.05`。报告有方向召回率及实测 FDR。前者以所有注入窗口为分母，正确检出还要求方向一致。后者为每次未注入窗口占全部检出窗口的比例再取平均，无检出时记为零。主汇总对三个非零效应等权平均。[甲基化模拟检出与零差异对照](https://pmc.ncbi.nlm.nih.gov/articles/PMC6587918/)

### 细胞类型识别

用真实训练数据拟合区域填补、标准化、50 维 PCA 和距离加权 30 近邻分类器，分别预测真实留出和各合成数据的 Subclass。以真实留出的 Subclass 集合计算宏平均 F1，各亚类等权。[单细胞甲基组近邻标签转移](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347942/)

`downstream/summary.csv` 为三项任务的主汇总，真实留出与合成数据均有得分。目录同时保存聚类重复和细胞级分组、类型预测、差异注入真值和分效应结果，以及五面板英文汇总图 `figures/downstream_scores`（聚类 ARI、注释宏平均 F1、0.3 / 0.6 / 1.0 SD 方向召回率）。实测 FDR 按注入强度保存在 `dmr_summary.csv`，含零注入对照。

### 合成训练、真实留出测试

```bash
python -m evaluate.任务二.transfer --config 独立评估配置.yaml
```

配置同时指定真实训练、真实留出及所选基线的合成矩阵。共同的选区、缩放和 PCA 使用真实训练参照。对留出的每个亚类，按各训练来源中可用的最小数量无放回抽样，分别用等量真实和合成细胞拟合 kNN，并统一在真实留出上评分。默认报告三次配对抽样的宏平均 F1、逐亚类 F1、训练清单和真实留出逐细胞预测。三次抽样共用已有合成矩阵。

## 任务三（计算效率与可扩展性）

发布版 simDNAm 独立测量固定天然区域轴的生成效率。默认在单卡上为 128、512 和 1,169 个细胞各运行三次，保持 50 步 DDIM 和发布权重。逐次记录模型载入、潜采样、解码、校验与写盘的时间、峰值显存和主机内存。生成吞吐量计入采样、解码、校验和写盘，端到端时间还计入输入与权重载入。

图 6 的四组实验在同一张物理 GPU 上按训练、全维生成、Copula 采样、保真性对照的顺序执行。四组逐次测量、设备 UUID 和整卡状态采样记录一并发布。绘图 Notebook 会核对四组记录的 GPU UUID。 [统一测量协议](../outputs/reports/Figure6_simDNAm/single_gpu_protocol.json) · [源数据](../outputs/reports/Figure6_simDNAm/Figure6_Liu2023_SourceData.zip) · [绘图入口](../draw/Figure6_Liu2023_Efficiency.ipynb)

```bash
export CUDA_VISIBLE_DEVICES=GPU-85aaaf21-1465-0024-3d9f-06252f56aa36
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
run_root=/home/sccasimp/data/xb/outputs/simscDNAm/figure6-single-gpu-repeat
python -m evaluate.任务三.simdnam_training --gpu-id "$CUDA_VISIBLE_DEVICES" --output "$run_root/a"
python -m evaluate.任务三.simdnam --device cuda:0 --threads 8 --output "$run_root/b"
python -m evaluate.任务三.copula --output "$run_root/c"
python -m evaluate.任务三.tradeoff --output "$run_root/d"
```

`evaluate/任务三/evaluate.py` 提供 simscDNAm 和七种基线的双轴规模实验。各方法共享嵌套的 Liu2023 分层输入子集。规模设计参考 [Liang 等，Genome Biology，2025](https://link.springer.com/article/10.1186/s13059-025-03505-w) 和 [单细胞与空间模拟方法系统评估，Genome Biology，2024](https://link.springer.com/article/10.1186/s13059-024-03290-y)。

| 规模 | 训练细胞 | 目标细胞 | 总区域 |
| --- | ---: | ---: | ---: |
| 基准 | 512 | 128 | 4,000 |
| 增加细胞 | 1,024 | 256 | 4,000 |
| 增加区域 | 512 | 128 | 8,000 |

每个组合独立运行两次，CPU 预算为 8 线程。三种神经方法在同一设备运行，其余方法使用 CPU。耗时涵盖方法进程启动、估计或训练、生成、保存及方法内核验，共用子集构建在计时之外。每约 250 ms 采样进程树 RSS 和 CUDA 进程显存，显存由 `nvidia-smi` 读取。短于采样间隔的峰值可能漏记，RSS 包含子进程的映射内存。吞吐量使用目标细胞数除以端到端耗时。

可指定 `--epoch-budget 1`，即神经方法每个训练阶段最多一轮，使用正式采样协议。simscDNAm 使用发布时入选的 `frozen_beta_1e6` 候选和 50 步 DDIM。此设置衡量固定训练预算下的规模开销。省略 `--epoch-budget` 可用各方法的标准训练日程在相同子集上运行。

`efficiency/epoch_1/` 保存每次运行的 `runs.csv`、汇总 `summary.csv`、设备和输入签名 `protocol.json`及独立日志。常规评估仅写出计算效率数据，效率图另行补充。失败和超时保留在逐次记录，汇总仅使用通过输出区域轴和目标配额核验的运行。
