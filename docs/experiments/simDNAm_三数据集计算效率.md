# simDNAm 三数据集计算效率

使用 Liu 2021、Liu 2023 和 Tian 2023 的完整项目队列，在同一张 RTX PRO 5000 72GB Blackwell 上完成 **13 个训练条件和 9 个生成条件**，每个条件重复三次。

## 已训练模型的生成成本（主文建议）

主任务是在每套数据的全部天然窗口上生成 512 个细胞。这是三队列都已实测的最大共同细胞数。另一项任务按各队列实际留出细胞数生成数据，用于说明实际使用成本。两项任务均采用 50 步 DDIM 和秩 32 的 Copula，每个条件报告三次独立进程测量的中位数。

| 数据集 | 天然窗口数 | 生成 512 个细胞耗时，秒（最小–最大） | 主机峰值 RSS（GiB） | PyTorch 峰值保留显存（MiB） |
| --- | ---: | ---: | ---: | ---: |
| Liu 2021 | 272,544 | 36.06（33.23–37.49） | 2.42 | 706 |
| Liu 2023 | 272,544 | 35.25（34.33–35.41） | 2.48 | 588 |
| Tian 2023 | 308,814 | 32.43（30.88–32.91） | 2.52 | 978 |

计时从打开输入 H5AD 和载入权重开始，到合成矩阵通过校验并写入 H5AD 为止。主机峰值 RSS 由父进程每 0.1 秒采样生成进程的驻留内存得到。显存采用 PyTorch 分配器的 `max_memory_reserved`，整卡占用另见后台采样。Tian 2023 的窗口数更高，跨队列耗时同时反映窗口数和队列组成。吞吐量可由细胞数除以耗时得到，128 细胞档、训练窗口扫描和阶段明细见下方完整记录。[三次重复的原始值](../../outputs/reports/Figure6_simDNAm/三数据集生成逐次.csv)

**与相关研究对照后仍缺的证据**

- **相对效率。** 单细胞模拟基准 SimBench 对不同方法记录耗时和内存。潜空间扩散模型 TabSyn 在相同输出规模下比较各方法的采样时间，同时评价生成质量。若主张 simDNAm 比已有方法更快，最小补测是在三个队列分别用旧版 simscDNAm 作对照，按相同的 512 个细胞模板、天然窗口、物理 GPU、CPU 线程及写盘口径各测三次，并在计时产物上核查已有的甲基化分布 1-Wasserstein 距离。历史任务混合了训练、生成及可能的等待，无法从中算出生成加速比。[SimBench，Nature Communications](https://www.nature.com/articles/s41467-021-27130-w) · [TabSyn，ICLR 2024，附录 F.1](https://openreview.net/pdf?id=4Ay23yeuz0#page=21)
- **首次使用成本。** 现有训练实验在固定 1,152 个细胞上对 VAE 和 DiT 各优化两轮，只能说明固定更新预算下的耗时和显存。若主文还讨论从头建模，三队列各需按发布配置单独记录从读入训练数据到最终检查点可用的墙钟时间，涵盖 VAE、DiT、Copula 拟合、选模和保存。这与可反复生成的单次成本分开报告。[训练逐次记录](../../outputs/reports/Figure6_simDNAm/三数据集训练逐次.csv)

**可用于论文结果段的文字**

我们在 Liu 2021、Liu 2023 和 Tian 2023 三个单细胞 DNA 甲基化数据集上评估了已训练 simDNAm 模型的生成成本。在同一张 NVIDIA RTX PRO 5000 GPU 上，保留各队列全部天然基因组窗口并生成 512 个细胞，三次技术重复的端到端耗时中位数分别为 36.06、35.25 和 32.43 秒。三个队列的主机峰值驻留内存中位数为 2.42–2.52 GiB，PyTorch 峰值保留显存中位数为 588–978 MiB。按各队列实际留出规模生成 533、1,169 和 1,523 个细胞时，耗时分别为 36.45、67.13 和 71.07 秒。联合解码占这三项全量任务端到端耗时的中位数分别为 84.2%、85.5% 和 80.6%，是当前实现中耗时最长的阶段。

## 文献依据

| 原始研究 | 采用的实验设计 |
| --- | --- |
| Cao 等，*Nature Communications*，2021 | SimBench 随细胞数改变规模，分开计时参数估计与模拟，重复测量耗时和内存。[论文](https://www.nature.com/articles/s41467-021-27130-w) |
| Crowell 等，*Genome Biology*，2023 | 一次只改变基因数或细胞数，分别记录拟合与模拟，支持把天然窗口数和细胞数设为两个规模轴。[论文](https://doi.org/10.1186/s13059-023-02904-1) |
| Zhang 等，*Nature Methods*，2024 | SnapATAC2 按输入规模报告墙钟时间和内存，并明确标出无法完成的配置。三套队列使用相同 GPU、线程预算和阶段边界。[论文](https://www.nature.com/articles/s41592-023-02139-9) |

## 三套全量队列的统一方案

| 数据集 | 真实训练细胞 | 留出及全量生成细胞 | 天然窗口 | 留出亚类 |
| --- | ---: | ---: | ---: | ---: |
| Liu 2021 | 2,092 | 533 | 272,544 | 41 |
| Liu 2023 | 4,675 | 1,169 | 272,544 | 22 |
| Tian 2023 | 6,054 | 1,523 | 308,814 | 73 |

[队列来源与划分](../../outputs/README.md) · [Liu 2021 和 Tian 2023 的天然窗口清单](../../outputs/reports/cross_dataset_20261129/队列.csv)

1. **训练随窗口规模扩展。** 每个队列从内部训练划分按亚类分层固定抽取 1,152 个细胞，复用原基准的分层和种子 42。在各自天然轴上建嵌套子集，测 4,096、16,384、65,536、272,544 个窗口，Tian 2023 加测 308,814 全轴。每个条件用种子 42、43、44 独立初始化。VAE 和 DiT 各优化两轮，分别为 96 和 18 次更新。GPU 传输、参数初始化和潜变量缓存各有单独计时。主训练指标是 VAE 优化、潜变量缓存及 DiT 优化的总时间和最高张量显存。Copula 拟合、强度选择、检查点读写和 H5AD 读取在主训练指标之外。
2. **生成随细胞规模扩展。** 使用各队列独立拟合的检查点和原生天然轴，统一 50 步 DDIM、秩 32 Copula 和载荷强度 1.5。按留出行序等间隔选择 128、512 和该队列全部留出细胞，各做三次。记录载入权重、潜采样、联合解码、校验与 H5AD 写盘，以及峰值张量显存、保留显存和主机 RSS。端到端耗时计入载入。另报告端到端吞吐量（生成细胞数除以端到端秒数）。原 Figure 6 的吞吐量列使用载入后的耗时，可继续作为生成阶段吞吐量。Tian 2023 的天然窗口数高于两套 Liu 数据，因此共同细胞数下的原生轴比较仍包含窗口规模差异。
3. **汇总与验收。** 在同一物理 GPU 上使用 8 个 CPU 线程顺序运行，记录软件版本和整卡背景负载。显示三个原始点及中位数和最小值至最大值。训练应有 39 个成功组合，生成应有 27 个成功组合。按队列核查成功数、阶段时间及输出形状，并用保存的全量 H5AD 核对区域顺序、留出行序及亚类配额。失败和超时用日志记录。

## 三数据集同卡实测结果

本批次于 2026 年 12 月 2 日运行，使用 PyTorch `2.13.0.dev20260511+cu132`，物理 GPU UUID 后缀为 `c6cb4`。三队列顺序完成，背景负载每 8 秒采样，共 167 条。九档生成的保留产物都核对了输出形状、留出行序、亚类、区域轴、采样配置和数值范围。 [统一协议](../../outputs/reports/Figure6_simDNAm/三数据集统一协议.json) · [整卡采样](../../outputs/reports/Figure6_simDNAm/三数据集整卡采样.csv)

### 生成规模与资源

每档三次。时间为中位数（最小–最大），吞吐量、峰值保留显存和主机峰值 RSS 为中位数。吞吐量计入输入与权重载入、采样、解码、校验和写盘。

| 数据集 | 生成细胞 | 端到端耗时（秒） | 端到端吞吐量（细胞/秒） | 峰值保留显存（MiB） | 峰值 RSS（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liu 2021 | 128 | 14.28（13.93–16.19） | 8.96 | 660 | 1.92 |
| Liu 2021 | 512 | 36.06（33.23–37.49） | 14.20 | 706 | 2.42 |
| Liu 2021 | **533** | **36.45（36.05–39.17）** | 14.62 | 704 | 2.50 |
| Liu 2023 | 128 | 14.45（14.39–14.90） | 8.86 | 542 | 1.92 |
| Liu 2023 | 512 | 35.25（34.33–35.41） | 14.53 | 588 | 2.48 |
| Liu 2023 | **1,169** | **67.13（65.58–67.63）** | 17.41 | 588 | 3.17 |
| Tian 2023 | 128 | 15.60（12.49–18.30） | 8.20 | 932 | 2.00 |
| Tian 2023 | 512 | 32.43（30.88–32.91） | 15.79 | 978 | 2.52 |
| Tian 2023 | **1,523** | **71.07（69.01–76.15）** | 21.43 | 976 | 4.13 |

从 128 到全量时，三个队列的端到端吞吐量均上升。全量生成的三队列联合解码时间占比中位数分别为 84.2%、85.5% 和 80.6%。各自全量的峰值保留显存中位数都低于 1 GiB，主机 RSS 中位数增至 2.50–4.13 GiB。 [生成汇总](../../outputs/reports/Figure6_simDNAm/三数据集生成汇总.csv) · [生成逐次记录](../../outputs/reports/Figure6_simDNAm/三数据集生成逐次.csv)

### 窗口规模与短预算训练

| 数据集 | 全轴窗口数 | 全轴短预算训练耗时中位数（秒） | 4,096 窗口张量显存峰值中位数（GiB） | 全轴张量显存峰值中位数（GiB） |
| --- | ---: | ---: | ---: | ---: |
| Liu 2021 | 272,544 | 1.31 | 0.30 | 2.98 |
| Liu 2023 | 272,544 | 1.48 | 0.29 | 2.52 |
| Tian 2023 | 308,814 | 1.46 | 0.31 | 4.23 |

固定 1,152 个细胞和优化次数后，各规模的训练核心耗时中位数在 1.25–1.56 秒之间，峰值显存随窗口数增加。Tian 2023 在共同的 272,544 窗口档使用 3.77 GiB，扩展至全轴后使用 4.23 GiB。一次性 H5AD 读取分别为 30.94、41.21 和 43.40 秒，单列在协议中。 [训练汇总](../../outputs/reports/Figure6_simDNAm/三数据集训练汇总.csv) · [训练逐次记录](../../outputs/reports/Figure6_simDNAm/三数据集训练逐次.csv)

图的 **a–b** 对照四个共同窗口规模，Tian 2023 的额外全轴档见上表。**c** 展示 512 细胞档中端到端耗时居中的一次完整运行。**d–f** 显示 128、512 和各自全量档。空心符号为中位数，竖线为三次技术重复的最小值至最大值，浅色点为每次观测。 [矢量图 PDF](../../outputs/figures/Figure6_ThreeDatasets_Efficiency.pdf) · [绘图本](../../draw/Figure6_ThreeDatasets_Efficiency.ipynb)

## 历史参照

### 三个研究的同卡历史运行

以下三个子队列均使用设备 UUID 后缀为 `aa36` 的 RTX PRO 5000 72GB Blackwell，各运行一次。墙钟时间取外层任务开始与完成的差值，覆盖独立训练、生成、写盘、产物核验和可能的资源等待。输入规模、亚类组成和共享服务器负载有差异。

| 数据集 | 子队列 | 训练细胞 | 生成细胞 | 天然窗口 | 任务用时 |
| --- | --- | ---: | ---: | ---: | ---: |
| Liu 2021 | GSE131354 | 144 | 37 | 272,544 | 50.73 秒 |
| Liu 2023 | GSE215213 | 957 | 241 | 272,544 | 8.56 分钟 |
| Tian 2023 | GSE167577 | 1,910 | 480 | 308,814 | 26.14 分钟 |

全量历史任务中，Liu 2021 完成训练并生成 533 个细胞，用时 28.88 分钟。Tian 2023 完成训练并生成 1,523 个细胞，用时 61.22 分钟。两条全量记录使用不同的物理 GPU。历史外层时长用于说明任务实际完成规模，阶段耗时和峰值内存需要单独采集。 [11 条历史计时及 GPU UUID](../../outputs/reports/Figure6_simDNAm/三数据集历史计时.csv) · [原始开始结束及输出核验](../../outputs/reports/cross_dataset_20261129/运行协议.json)

### Liu 2023 全量队列的 Figure 6 基准

| 生成细胞 | 端到端秒，中位数（最小–最大） | 端到端细胞/秒，中位数 | 峰值保留显存 MiB | 峰值 RSS GiB，中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 30.94（29.47–35.82） | 4.14 | 542 | 1.92 |
| 512 | 96.61（93.62–100.44） | 5.30 | 588 | 2.48 |
| 1,169 | 187.64（183.17–197.10） | 6.23 | 588 | 3.29 |

全量生成中，联合解码占三次端到端耗时的 88.8%–90.2%。短预算训练从 4,096 扩展到 272,544 个窗口，峰值张量显存由 295.7 MiB 增至 2,583.8 MiB。四档训练时间中位数为 2.39、2.72、2.56 和 2.33 秒，在这组短预算实测中未呈单调上升。 [生成逐次实测](../../outputs/reports/Figure6_simDNAm/runs.csv) · [训练逐次实测](../../outputs/reports/Figure6_simDNAm/training_runs.csv) · [单卡协议](../../outputs/reports/Figure6_simDNAm/single_gpu_protocol.json)

## 服务器复测命令

在服务器仓库中使用带 `--sizes` 参数的训练计时入口。命令根据已发布的路径读取数据和检查点，为每次新运行建立独立目录。正式批次先顺序测三个队列的 128 细胞档，再依次测训练、512 细胞和全量生成。实际命令、源码签名和执行顺序见统一协议。

```bash
set -euo pipefail
cd /home/sccasimp/program/xb/simscDNAm
source /home/sccasimp/anaconda3/etc/profile.d/conda.sh
conda activate simscDNAm

base=/home/sccasimp/data/xb/outputs/simscDNAm
existing="$base/cross-dataset-20261129-n9-v1"
export CUDA_VISIBLE_DEVICES="${SIMDNAM_BENCHMARK_GPU:-GPU-24a0952a-263d-5144-4379-508fc70c6cb4}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

declare -A prepared=(
  [liu2021]="$existing/liu2021/full/data"
  [liu2023]="$base/min10-natural/preprocessing/liu2023/full"
  [tian2023]="$existing/tian2023/full/data"
)
declare -A weights=(
  [liu2021]="$existing/liu2021/full/simDNAm/weights"
  [liu2023]="$base/simDNAm/liu2023/natural"
  [tian2023]="$existing/tian2023/full/simDNAm/weights"
)
declare -A heldout=([liu2021]=533 [liu2023]=1169 [tian2023]=1523)
cohorts=(liu2021 liu2023 tian2023)

for dataset in "${cohorts[@]}"; do
  for input in "${prepared[$dataset]}"/{TrainingReal,HeldoutReal}.h5ad \
      "${weights[$dataset]}"/{四状态VAE.pt,DiT潜扩散.pt,低秩载荷.pt,联合解码选模.json}; do
    if [[ ! -r "$input" ]]; then printf '缺少输入 %s\n' "$input" >&2; exit 1; fi
  done
done

root=$(mktemp -d "$base/efficiency-three-cohorts.XXXXXX")
printf '输出目录 %s\n' "$root"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
  --query-gpu=timestamp,uuid,name,driver_version,memory.total,memory.used,utilization.gpu \
  --format=csv,nounits --loop=8 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

for dataset in "${cohorts[@]}"; do
  mkdir -p "$root/$dataset"
  sizes=(4096 16384 65536 272544)
  if [[ "$dataset" == tian2023 ]]; then sizes+=(308814); fi
  python -u -m evaluate.任务三.simdnam_training \
    --training "${prepared[$dataset]}/TrainingReal.h5ad" \
    --output "$root/$dataset/training" --gpu-id "$CUDA_VISIBLE_DEVICES" \
    --sizes "${sizes[@]}" 2>&1 | tee "$root/$dataset/训练.log"
  python -u -m evaluate.任务三.simdnam \
    --training "${prepared[$dataset]}/TrainingReal.h5ad" \
    --target "${prepared[$dataset]}/HeldoutReal.h5ad" --weights "${weights[$dataset]}" \
    --output "$root/$dataset/generation" --device cuda:0 --threads 8 \
    --sizes 128 512 "${heldout[$dataset]}" --repeats 3 --seed 42 2>&1 | tee "$root/$dataset/生成.log"
done
```
