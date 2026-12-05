# 多层次分布保真性评价

Liu2023 留出队列上的比较显示，simDNAm 在预设的距离分层共甲基化误差上最低，在 PCA 空间中的局部来源混合度位居第二。

**a** Liu2023 全量队列中 simDNAm 和六种基线的六项指标。用于拟合评估统计量的真实训练集有 4,675 个细胞。真实留出和每种合成数据各有 1,169 个细胞，涵盖 22 个 Subclass 和 272,544 个天然窗口。A1 的 1-WD、MSE 和 Pearson 按留出队列的 Subclass 比例加权。端点误差是精确 0 和精确 1 的比例绝对差之和，单位为百分点。A2 为距离分层曲线的平均绝对误差。A3 为基于 30 个近邻的 miLISI。底色表示各指标列内的名次，深色代表较优。

**b** 天然同染色体区域对的距离分层 Pearson 相关。每个数据集在各 Subclass 内减去自身 5–10 Mb 层的平均相关，图中曲线再对三个有效 Subclass 等权平均。上图为全尺度，下图放大接近零的区间。蓝色虚线为从真实训练集中按来源分层抽取的独立对照。A2 得分先在各 Subclass 内计算五个近距层与真实留出之间的绝对差，再对距离层和 Subclass 等权平均。

**c** 三个文献锚定窗口的甲基化分布直方图。Tle4 基因体窗口展示 L6 CT CTX Glut 与 Pvalb Gaba，对应 Liu 等图 1d 的亚类对比。Rasgrf2 的 10 kb 窗口完整覆盖图 3e 报告的 DMR。Lingo2 的窗口覆盖图 4f 所报 25 kb TSS 区间的中点。后两个窗口展示本留出队列中的 L2/3 IT CTX Glut 与 L6 CT CTX Glut。全部坐标为 mm10。每一列将该方法的合成分布与灰色的真实留出分布叠加。横轴将 0 到 1 等宽分为 30 组，每组概率以全部有限观测为分母。同一行使用相同纵轴尺度。图中 Out 标示合成有限值超出此区间的比例，越界值保留在分母中。 [Liu 等，Nature，2023](https://doi.org/10.1038/s41586-023-06805-y)

**d** 每个子图使用同一个真实留出集和对应方法的合成细胞，在 50 维 PCA 坐标上独立拟合联合 UMAP。每格显示全部 2,338 个细胞，蓝色为真实留出细胞，橙色为合成细胞。八种方法共用 30 个邻居、最小距离 0.30、欧氏距离和随机种子 2022（umap-learn 0.5.12）。右上角是 50 维 PCA 空间中的 30 近邻 miLISI，先按 Subclass 取中位数，再等权平均。

本图各指标是固定留出队列和本轮生成结果的描述性估计。图注可随最终编排调整图号。

同一 Liu2023 留出队列的细胞级和窗口级缺失率复现结果见[缺失模式保真性补充表](../../docs/experiments/simDNAm_Liu2023_结果.md#缺失模式保真性)。

## 作图源数据

- panel_a_scores.csv 含六列全精度得分。
- panel_b_profiles.csv 含每个 Subclass、方法和距离层的共同有效区域对数、原始平均 Pearson 及远距校正结果。分层对照和协议记录在 a2_protocol.json。
- panel_c_windows.csv 记录各面板的 mm10 窗口、亚类和文献定位。panel_c_values.csv.gz 与 panel_c_counts.csv 分别保存展示值和每组有限观测数。panel_c_histograms.csv 提供直方图的分箱边界、概率、样本数和越界比例。
- panel_d_umap.csv.gz 保存八个独立联合 UMAP 的点坐标和来源。参数扫描比较了 15、30、50 个邻居与最小距离 0.10、0.30 的组合。邻居保留率为 PCA 空间和二维嵌入中 `k` 个近邻的平均重合比例。Trustworthiness15 为在相同两空间中按 15 个邻居计算的信赖度。最小距离设为 0.30 时，15 近邻图有 3–6 个连通分量，30 近邻时八种方法中七种连通，且 15 近邻保留率中位数高于 50 近邻（46.0% 对 45.1%）。 [UMAP 参数扫描](Figure4_Liu2023_SourceData/umap_parameter_sweep.csv)
- missingness_scores.csv、missingness_cells.csv 和 missingness_protocol.json 保存缺失模式补充表的全精度得分、逐细胞缺失窗口数和输入协议。
- [作图源数据目录](Figure4_Liu2023_SourceData)包含绘图所需输入。从项目根目录打开[绘图 Notebook](../../draw/Figure4_Liu2023_Fidelity.ipynb)，按顺序运行即可重新导出图。

## 排版参考

分布比较与低维嵌入并列的布局参考了两项单细胞模拟研究。深蓝圆角标题栏、浅灰页内渐变和细边框沿用模型概览图的风格。 [scDesign3，Nature Biotechnology](https://doi.org/10.1038/s41587-023-01772-1) · [scReadSim，Nature Communications](https://doi.org/10.1038/s41467-023-43162-w)

图 d 参考单细胞模拟研究将真实与生成细胞的低维分布与 miLISI 并列呈现。参数选择参考单细胞嵌入的邻域保真度检验，并在本队列上统一比较。 [simCAS 图 2d](https://pmc.ncbi.nlm.nih.gov/articles/PMC10394124/#btad453-F2) · [scDEED](https://doi.org/10.1038/s41467-024-45891-y)
