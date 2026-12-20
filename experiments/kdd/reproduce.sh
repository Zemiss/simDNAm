#!/usr/bin/env bash
# 从项目根目录执行。训练须使用单张可用 CUDA 卡和一个新的输出目录。
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export KDD_ROOT="${KDD_ROOT:-$HOME/data/xb/outputs/simscDNAm}"
export KDD_RUN="${KDD_RUN:-kdd27_reproduction}"
if [[ -e "$KDD_ROOT/$KDD_RUN" ]]; then
    echo '复现目录已存在，请使用新的 KDD_RUN。' >&2
    exit 1
fi
entry=experiments/kdd/run.py
python "$entry" train rank 42 272544
for seed in 43 44; do
    python "$entry" train fit "$seed" 272544
done
for seed in 42 43 44; do
    python "$entry" train stat "$seed" 272544
    python "$entry" counts "$seed"
done
for n in 4096 16384 65536 131072 272544; do
    python "$entry" train scale 42 "$n"
done
for dataset in Liu2023-cell Liu2021 Tian2023 Liu2023-10C_190411 Liu2023-12B_190314; do
    python "$entry" score "$dataset" main
done
python "$entry" score Liu2023-cell mechanism
python "$entry" score Liu2023-cell rank
for dataset in Liu2023-cell Liu2023-10C_190411 Liu2023-12B_190314; do
    python "$entry" power "$dataset"
    for task in fine controls pattern; do
        python "$entry" power "$dataset" "$task"
    done
done
python "$entry" power Liu2023-cell replication
python "$entry" power Liu2023-cell pattern replication
for dataset in Liu2023-cell Liu2021 Tian2023 Liu2023-10C_190411 Liu2023-12B_190314; do
    python "$entry" regional "$dataset" atlas
    python "$entry" regional "$dataset" atlas fresh
done
for seed in 42 43 44; do
    python "$entry" regional Liu2023-cell "$seed"
    python "$entry" regional Liu2023-cell "$seed" fresh
done
echo "原始输出位于 $KDD_ROOT/$KDD_RUN"