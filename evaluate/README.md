# Liu2023 模拟评估 2.0

从仓库根目录，在 `simscDNAm` 环境运行。默认训练参照和留出数据取自 `min10-natural`，本地配置使用同一目录结构。两个配置中的相对路径均以 YAML 所在目录为起点。

```sh
python -m evaluate.任务一.benchmark.evaluate --mode full
python -m evaluate.任务一.benchmark.evaluate --mode quick
python -m evaluate.任务二.evaluate
python -m evaluate.任务三.evaluate --device cuda:1 --epoch-budget 1
```

主队列沿用正式划分和训练每类至少 10 个细胞的过滤规则。真实训练 4,675 个细胞，真实留出和每种合成数据均为 1,169 个细胞、22 个 Subclass。所有默认输入均为 272,544 个天然区域，区域名称和顺序必须逐列一致。完整、快速和下游评估共用配置中的 simscDNAm、simDNAm 和七种基线。旧方法的天然区域版位于 `liu2023-natural-release/baselines/`。基线说明见 [baseline/README.md](../baseline/README.md)。

## 任务一（A1–A3 生成保真性）

- **完整模式**生成 A1–A3 的主指标、源数据和图。A1 包含加权 1-WD、MSE、Pearson、端点比例误差和区域分布图。A2 包含距离分层共甲基化误差、分层曲线及天然区域 Spearman 辅助统计。A3 包含基于独立真实训练参照的 ANOVA、PCA、30-NN miLISI 及联合 UMAP。
- **快速模式**输出 A1 端点比例误差、A2 距离分层共甲基化误差和 A3 miLISI。

**端点比例误差（Endpoint Inflation Error）**是合成与真实留出数据在精确值 0、1 处的占比绝对差之和，单位为百分点，越小越好。在各自入选的评估细胞和自然区域中合并全部有限观测计算，排除复制区域。直接比较原始值。如果任一数据没有有限观测，该指标为空。完整模式也在 `A1/A1_summary.csv` 中写出该指标。

**A2 距离分层共甲基化误差**在完整和快速模式采用同一口径，使用真实训练细胞最多、且真实留出至少有 100 个细胞的前三个 Subclass。每个亚类先从真实训练集按来源留出等量对照，用其余训练细胞筛选覆盖率至少 50% 且有变异的常染色体天然 10 kb 窗口。按同染色体距离 10、20–50、60–100、110–500、510–2,000 kb 和 5–10 Mb 分层，每层抽取最多 3,000 对。`a2_excluded_pairs_csv` 指定模型内部选模用过的区域对，评估时排除。

逐对用至少 30 个共同观测细胞计算带符号的 Pearson。各方法和真实对照共用有效区域对，每层至少保留 300 对。各近距层的平均 Pearson 减去该数据自身 5–10 Mb 层的均值，再计算合成与真实留出之间的绝对差，按距离层和 Subclass 等权平均，越低越好。`run_summary.json` 记录有效亚类、分层相关、独立真实分样与保留缺失位置的逐列打乱对照。没有可评分亚类时，汇总中的 A2 为空。

完整模式的 A2 汇总为 `A2/A2_distance_summary.csv`。有可评分亚类时，另存 `A2/A2_distance_profiles.csv` 和 `A2/figures/A2_distance_comethylation` 图。单独运行 `python -m evaluate.任务一.A2.evaluate` 采用相同的完整 A2 流程。

两种模式各自写入 `benchmark/full/` 与 `benchmark/quick/`，汇总文件均为 `summary.csv`。完整模式下的逐实验目录保留正式评估的文件命名。

## 任务二（下游分析）

### 无监督聚类

用真实训练数据选覆盖率至少 10% 的高方差天然区域，最多 10,000 个。真实留出和各合成数据独立做中位数填补、观测标准差缩放、50 维 PCA、加权 30 近邻图及 Leiden 聚类。Leiden 使用模块度和分辨率 1.0，运行三个种子。Subclass 标签只用于评分，主指标为三个种子的平均 ARI。[Liu 等，Nature，2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10719113/)

### 已知真值的差异甲基化识别

选取真实留出细胞数最多、且各数据集均至少有 40 个细胞的前三个 Subclass。同一亚类内按各背景共有的细胞数取样，尽量等量分成处理组和对照组，有来源信息时在来源内分组。每个亚类随机抽取最多 10,000 个天然窗口，保留所有数据集和五次分组均可检验的窗口。每组、每窗口至少需要 10 个有限观测。

每次从共同窗口中随机选约 5% 作为真值，使用相同的位置和方向，在处理组注入 0.3、0.6 或 1.0 个观测标准差的均值偏移。各背景使用该窗口两组合并的注入前标准差，保留各组方差和缺失位置。效应以标准差为单位，适用于使用原生计数或分数的基线。另跑零注入对照。对每个窗口做双侧 Welch 检验，在共同窗口中做 BH 校正，使用 `q ≤ 0.05`。报告有方向召回率及实测 FDR。前者以所有注入窗口为分母，正确检出还要求方向一致。后者为每次未注入窗口占全部检出窗口的比例再取平均，无检出时记为零。主汇总对三个非零效应等权平均。[甲基化模拟检出与零差异对照](https://pmc.ncbi.nlm.nih.gov/articles/PMC6587918/)

### 细胞类型识别

用真实训练数据拟合区域填补、标准化、50 维 PCA 和距离加权 30 近邻分类器，分别预测真实留出和各合成数据的 Subclass。以真实留出的 Subclass 集合计算宏平均 F1，各亚类等权。[单细胞甲基组近邻标签转移](https://pmc.ncbi.nlm.nih.gov/articles/PMC13347942/)

`downstream/summary.csv` 为三项任务的主汇总，真实留出与合成数据均有得分。目录同时保存聚类重复和细胞级分组、类型预测、差异注入真值和分效应结果，以及英文汇总图。

## 任务三（计算效率与可扩展性）

发布版 simDNAm 独立测量固定天然区域轴的生成效率。默认在单卡上为 128、512 和 1,169 个细胞各运行三次，保持 50 步 DDIM 和发布权重。逐次记录模型载入、潜采样、解码、校验与写盘的时间、峰值显存和主机内存。生成吞吐量计入采样、解码、校验和写盘，端到端时间还计入输入与权重载入。

图 6 的其余实验分别由 `evaluate/任务三/simdnam_training.py`、`evaluate/任务三/copula.py` 和 `evaluate/任务三/tradeoff.py` 实现。四组测量及对应协议位于 `outputs/reports/Figure6_simDNAm/`。绘图 Notebook 直接读取这个目录的逐次结果。 [绘图入口](../notebooks/Figure6_Liu2023_Efficiency.ipynb)

```bash
python -m evaluate.任务三.simdnam --device cuda:0 --output /home/sccasimp/data/xb/outputs/simscDNAm/evaluate2.0/liu2023/full/efficiency/simDNAm-natural-repeat
```

`evaluate/任务三/evaluate.py` 提供 simscDNAm 和七种基线的双轴规模实验。各方法共享嵌套的 Liu2023 分层输入子集。规模设计参考 [Liang 等，Genome Biology，2025](https://link.springer.com/article/10.1186/s13059-025-03505-w) 和 [单细胞与空间模拟方法系统评估，Genome Biology，2024](https://link.springer.com/article/10.1186/s13059-024-03290-y)。

| 规模 | 训练细胞 | 目标细胞 | 总区域 |
| --- | ---: | ---: | ---: |
| 基准 | 512 | 128 | 4,000 |
| 增加细胞 | 1,024 | 256 | 4,000 |
| 增加区域 | 512 | 128 | 8,000 |

每个组合独立运行两次，CPU 预算为 8 线程。三种神经方法在同一设备运行，其余方法使用 CPU。耗时涵盖方法进程启动、估计或训练、生成、保存及方法内核验，共用子集构建在计时之外。每约 250 ms 采样进程树 RSS 和 CUDA 进程显存，显存由 `nvidia-smi` 读取。短于采样间隔的峰值可能漏记，RSS 包含子进程的映射内存。吞吐量使用目标细胞数除以端到端耗时。

可指定 `--epoch-budget 1`，即神经方法每个训练阶段最多一轮，使用正式采样协议。simscDNAm 使用发布时入选的 `frozen_beta_1e6` 候选和 50 步 DDIM。此设置衡量固定训练预算下的规模开销。省略 `--epoch-budget` 可用各方法的标准训练日程在相同子集上运行。

`efficiency/epoch_1/` 保存每次运行的 `runs.csv`、汇总 `summary.csv`、设备和输入签名 `protocol.json`、资源曲线及独立日志。失败和超时保留在逐次记录，汇总仅使用通过输出区域轴和目标配额核验的运行。
