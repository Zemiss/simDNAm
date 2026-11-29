"""测量发布版 Copula 的低秩与稠密 Cholesky 实现。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import torch


OUTPUTS = Path('/home/sccasimp/data/xb/outputs/simscDNAm')
WEIGHTS = OUTPUTS / 'simDNAm/liu2023/natural'
PAIRED_REGIONS = (1024, 4096, 8192)
FULL_REGIONS = 272544
CELLS = 128
WARMUP_BATCHES = 5
MEASURED_BATCHES = 30
REPEATS = 3
SEED = 42


def prepare_low_rank(weights, strength):
    scaled = strength * weights
    norm = (1 + scaled.square().sum(dim=1)).sqrt()
    return scaled, norm


def prepare_dense(weights, strength):
    scaled, norm = prepare_low_rank(weights, strength)
    normalized = scaled / norm[:, None]
    correlation = normalized @ normalized.T
    correlation.diagonal().add_(norm.reciprocal().square())
    return (torch.linalg.cholesky(correlation),)


def sample_low_rank(state, cells, generator):
    scaled, norm = state
    factors = torch.randn((cells, scaled.shape[1]), device=scaled.device, generator=generator)
    noise = torch.randn((cells, scaled.shape[0]), device=scaled.device, generator=generator)
    return torch.special.ndtr((factors @ scaled.T + noise) / norm)


def sample_dense(state, cells, generator):
    cholesky, = state
    noise = torch.randn((cells, cholesky.shape[0]), device=cholesky.device, generator=generator)
    return torch.special.ndtr(noise @ cholesky.T)


def verify_covariance(weights, strength, cholesky):
    scaled, norm = prepare_low_rank(weights.double(), strength)
    normalized = scaled / norm[:, None]
    cholesky = cholesky.double()
    max_error, max_diagonal_error, squared_error, squared_target = 0., 0., 0., 0.
    for start in range(0, len(weights), 512):
        stop = min(start + 512, len(weights))
        block = slice(start, stop)
        target = normalized[block] @ normalized.T
        target[:, block].diagonal().add_(norm[block].reciprocal().square())
        reconstructed = cholesky[block] @ cholesky.T
        difference = reconstructed - target
        max_error = max(max_error, difference.abs().max().item())
        max_diagonal_error = max(max_diagonal_error, (reconstructed[:, block].diagonal() - 1).abs().max().item())
        squared_error += difference.square().sum().item()
        squared_target += target.square().sum().item()
    return {
        'max_absolute_correlation_error': max_error,
        'max_absolute_unit_diagonal_error': max_diagonal_error,
        'relative_frobenius_error': (squared_error / squared_target) ** 0.5,
    }


def time_method(prepare, sample, weights, strength, repeat):
    device = weights.device
    rng = torch.Generator(device=device).manual_seed(SEED + repeat)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    state = prepare(weights, strength)
    torch.cuda.synchronize(device)
    setup_seconds = time.perf_counter() - start
    setup_peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(MEASURED_BATCHES):
        sample(state, CELLS, rng)
    torch.cuda.synchronize(device)
    sample_seconds = (time.perf_counter() - start) / MEASURED_BATCHES
    sample_peak = torch.cuda.max_memory_allocated(device)
    return {
        'setup_seconds': setup_seconds, 'sample_seconds': sample_seconds,
        'peak_gpu_mib': max(setup_peak, sample_peak) / 2**20,
        'setup_peak_gpu_mib': setup_peak / 2**20, 'sample_peak_gpu_mib': sample_peak / 2**20,
        'representation_bytes': sum(tensor.numel() * tensor.element_size() for tensor in state),
    }


@torch.inference_mode()
def measure(output):
    device = torch.device('cuda:0')
    torch.set_float32_matmul_precision('highest')
    loading_file, strength_file = [WEIGHTS / name for name in ('低秩载荷.pt', '联合解码选模.json')]
    checkpoint = torch.load(loading_file, map_location='cpu', weights_only=True)
    strength = json.loads(strength_file.read_text(encoding='utf-8'))['选中强度']
    weights, rank = checkpoint['载荷'], checkpoint['秩']
    if weights.shape != (FULL_REGIONS, 32) or rank != 32 or not torch.isfinite(weights).all():
        raise ValueError('发布版载荷与预期区域数或秩不符，或存在非有限值')

    implementations = {'low_rank': (prepare_low_rank, sample_low_rank), 'dense': (prepare_dense, sample_dense)}
    permutation = torch.randperm(len(weights), generator=torch.Generator().manual_seed(SEED))
    records, validation = [], {}
    for regions in (*PAIRED_REGIONS, FULL_REGIONS):
        selected = weights if regions == FULL_REGIONS else weights[permutation[:regions].sort().values]
        inputs = selected.to(device=device, dtype=torch.float32)
        methods = ('low_rank', 'dense') if regions != FULL_REGIONS else ('low_rank',)
        for method in methods:
            prepare, sample = implementations[method]
            state = prepare(inputs, strength)
            rng = torch.Generator(device=device).manual_seed(SEED)
            for _ in range(WARMUP_BATCHES):
                sample(state, CELLS, rng)
            torch.cuda.synchronize(device)
            del state
        for repeat in range(1, REPEATS + 1):
            order = methods if repeat % 2 else reversed(methods)
            for method in order:
                measured = time_method(*implementations[method], inputs, strength, repeat)
                records.append(dict(regions=regions, repeat=repeat, implementation=method, **measured))
                print(f'{regions:>6} {method:>8} {repeat} {measured}', flush=True)
        if regions in PAIRED_REGIONS:
            cholesky, = prepare_dense(inputs, strength)
            errors = verify_covariance(inputs, strength, cholesky)
            if max(errors.values()) >= 1e-6:
                raise ValueError(f'{regions} 区域的相关矩阵重建误差超出容差：{errors}')
            validation[regions] = errors
            del cholesky
        del inputs

    protocol = {
        'source': str(WEIGHTS.relative_to(OUTPUTS)),
        'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (loading_file, strength_file)},
        'rank': rank, 'strength': strength, 'cells_per_batch': CELLS, 'dtype': 'float32（禁用 TF32）',
        'pytorch': torch.__version__, 'pytorch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'paired_regions': PAIRED_REGIONS, 'full_regions': FULL_REGIONS,
        'seed': SEED, 'repeats': REPEATS, 'warmup_batches_per_size_and_method': WARMUP_BATCHES,
        'measured_batches_per_repeat': MEASURED_BATCHES,
        'region_selection': '以种子 42 在 CPU 上打乱发布区域轴，各配对尺寸截取排列前 d 项后按原顺序排序。全尺寸使用完整发布区域轴。',
        'low_rank': '令 W 为发布载荷乘以选中强度，D = diag(sqrt(1 + row_sum(W²)))。生成 Φ((F Wᵀ + E) D⁻¹)，F、E 为独立标准高斯矩阵。',
        'dense': '显式构建 R = D⁻¹(W Wᵀ + I) D⁻¹，计算完整下三角 Cholesky 因子 L。生成 Φ(E Lᵀ)，其中 E 为标准高斯矩阵，矩阵乘法使用 PyTorch 通用稠密 GEMM。',
        'shared_marginals': '两种实现均输出逐区域标准高斯 CDF 分位数，可接入同一四状态逆边际映射与独立缺失门控。本微基准从已加载的载荷开始，在计算出分位数时结束。',
        'sample_tensor_layout': '两种实现都在每个 128 细胞批次一次生成全部 d 个区域的分位数张量。发布生成入口按 2,048 区域分块。',
        'setup_seconds': '计时从 GPU 上同一份原始载荷开始，低秩构建缩放载荷和归一化向量，稠密构建相关矩阵并做 Cholesky 分解。排除读盘和设备传输。',
        'sample_seconds': '保留构建结果，每轮计时 30 批新随机数、矩阵乘法和高斯 CDF，报告单批均值。使用 CPU 单调时钟计墙钟时间，并在每个计时阶段边界同步 CUDA。',
        'peak_gpu_mib': '两阶段各自的 PyTorch 已分配张量显存峰值取较大值，包括共用的 GPU 载荷输入、阶段内中间值和留存的采样表示。',
        'representation_bytes': '低秩为缩放载荷与归一化向量。稠密为一个未压缩的 float32 Cholesky 因子。',
        'full_dense_representation_bytes_theoretical': FULL_REGIONS**2 * 4,
        'full_dense_scope': '全尺寸稠密因子仅计算单个 float32 张量的理论存储字节。未构建，也未测量采样或显存峰值。',
        'covariance_validation': '对所有配对尺寸，用 float64 分块比较 float32 Cholesky 因子重建的 R 与由相同载荷独立计算的双精度低秩相关矩阵。三项误差的阈值均为 1e-6。',
        'covariance_errors_by_regions': validation,
    }
    with (output / 'copula_runs.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / 'copula_protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(OUTPUTS.resolve())
    output.mkdir(parents=True, exist_ok=True)
    measure(output)
