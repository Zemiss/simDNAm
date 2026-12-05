"""以固定的训练细胞和优化步数实测 simDNAm 的区域尺度效率。"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import anndata as ad
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F

from data.evaluation import natural_region_count, read_labels
from data.paths import OUTPUTS, check_output, require_environment
from data.training import internal_subclass_split


SIZES = (4096, 16384, 65536, 272544)
CELLS, EPOCHS, REPEATS = 1152, 2, 3
VAE_BATCH, DIT_BATCH, DECODE_REGIONS = 24, 128, 3072
WIDTH, TOKENS, BLOCK = 64, 8, 256
SEED = 42
FIELDS = ('regions', 'repeat', 'stage', 'seconds', 'peak_gpu_mib',
          'peak_reserved_gpu_mib', 'stage_start_gpu_mib', 'cells',
          'updates', 'seed', 'run_order')


def source_definitions():
    model_path = PROJECT / 'simDNAm/模型.ipynb'
    training_path = PROJECT / 'simDNAm/训练.ipynb'
    definitions = {}
    model_cells = json.loads(model_path.read_text(encoding='utf-8'))['cells']
    for cell in model_cells:
        if 'simdnam-definition' in cell.get('metadata', {}).get('tags', []):
            exec(compile(''.join(cell['source']), str(model_path), 'exec'), definitions)
    train_cells = json.loads(training_path.read_text(encoding='utf-8'))['cells']
    initialization = next(
        node for cell in train_cells if cell['cell_type'] == 'code'
        and 'def initialize_parameters(' in ''.join(cell['source'])
        for node in ast.parse(''.join(cell['source'])).body
        if isinstance(node, ast.FunctionDef) and node.name == 'initialize_parameters'
    )
    return definitions, compile(ast.Module(body=[initialization], type_ignores=[]), str(training_path), 'exec')


def read_source(path, sizes=SIZES):
    item = ad.read_h5ad(path, backed='r')
    try:
        if not item.var_names.is_unique or natural_region_count(item.var_names) != item.n_vars:
            raise ValueError('训练数据必须使用唯一的天然区域轴')
        if max(sizes) > item.n_vars:
            raise ValueError(f'请求 {max(sizes):,} 个区域，输入只有 {item.n_vars:,} 个天然区域')
        labels = read_labels(item, np.arange(item.n_obs))
        available, validation = internal_subclass_split(np.arange(item.n_obs), labels, 0.1, SEED)
        rows, _ = train_test_split(available, train_size=CELLS, stratify=labels[available], random_state=SEED)
        rows.sort()
        classes, class_id = np.unique(labels[rows], return_inverse=True)
        if len(classes) != len(np.unique(labels)):
            raise ValueError('抽取的细胞未覆盖全部 Subclass')
        matrix = np.empty((len(rows), item.n_vars), dtype=np.float32)
        for start in range(0, len(rows), 32):
            selected = rows[start:start + 32]
            values = item[selected].X
            matrix[start:start + len(selected)] = values.toarray() if hasattr(values, 'toarray') else values
        metadata = {'源矩阵形状': list(item.shape), '内部训练候选细胞数': len(available),
                    '内部验证排除细胞数': len(validation), '固定训练细胞行号': rows.tolist(),
                    'Subclass数': len(classes), 'Subclass细胞数': dict(zip(classes.tolist(), np.bincount(class_id).tolist()))}
        return matrix, class_id, classes, item.var_names.to_numpy(copy=True), metadata
    finally:
        item.file.close()


def gpu_snapshot(gpu_id):
    gpu_fields = 'index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version'
    query = ['nvidia-smi', '--id=' + gpu_id, '--format=csv,noheader,nounits']
    values = subprocess.check_output([*query, '--query-gpu=' + gpu_fields], text=True).strip().split(', ')
    if len(values) != len(gpu_fields.split(',')):
        raise RuntimeError('显卡状态查询未返回单个设备')
    result = dict(zip(gpu_fields.split(','), values))
    processes = subprocess.check_output(
        [*query, '--query-compute-apps=pid,used_gpu_memory'], text=True).strip().splitlines()
    result['活动计算进程数'] = sum(',' in line for line in processes)
    return result


def measure(stage, updates, operation, rows, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before_mib = torch.cuda.memory_allocated(device) / 2**20
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20
    reserved = torch.cuda.max_memory_reserved(device) / 2**20
    rows.append(dict(stage=stage, seconds=seconds, peak_gpu_mib=peak, peak_reserved_gpu_mib=reserved,
                     stage_start_gpu_mib=before_mib, updates=updates))
    return result


def benchmark(matrix, columns, class_index, classes, definitions, init_code, seed, device):
    records = []
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    n_fit, n_regions = len(matrix), len(columns)
    model = definitions['PerceiverZOIB'](n_regions, len(classes), WIDTH, TOKENS, BLOCK).to(device)
    class_id = torch.as_tensor(class_index, device=device)
    encode_states = definitions['encode_states']
    distribution_loss = definitions['distribution_loss']
    full_selection = n_regions == matrix.shape[1]

    def cache_training():
        data = torch.empty((n_fit, n_regions), device=device)
        states = torch.empty_like(data, dtype=torch.uint8)
        for start in range(0, n_fit, 128):
            stop = min(start + 128, n_fit)
            block = matrix[start:stop] if full_selection else matrix[start:stop, columns]
            x = torch.from_numpy(np.ascontiguousarray(block)).to(device)
            data[start:stop], states[start:stop] = encode_states(x)
        return data, states

    data, states = measure('data_to_gpu', 0, cache_training, records, device)
    initialization = dict(definitions, class_id=class_id, classes=classes, model=model,
                          n_fit=n_fit, n_regions=n_regions, data=data, states=states)
    exec(init_code, initialization)
    measure('vae_init', 0, initialization['initialize_parameters'], records, device)
    del initialization
    parameters = [p for name, p in model.named_parameters() if name != 'class_region']
    optimizer = torch.optim.AdamW([{'params': parameters, 'lr': 4e-4},
                                  {'params': [model.class_region], 'lr': 9e-5}], fused=True)

    def vae_update(batch, kl_weight):
        cols = torch.randint(n_regions, (DECODE_REGIONS,), device=device, generator=generator)
        x, s, ids = data[batch], states[batch], class_id[batch]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            mu, logvar = model.encode(x, s != 0, ids)
            noise = torch.randn(mu.shape, device=device, generator=generator)
            latent = mu + noise * (.5 * logvar).exp()
            prediction, shapes = model.decode(latent, ids, cols)
        state_nll, beta_nll = distribution_loss(prediction, shapes, x[:, cols], s[:, cols])
        kl = .5 * (mu.square() + logvar.exp() - logvar - 1.).mean()
        loss = state_nll + beta_nll + kl_weight * kl
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 5.)
        optimizer.step()
        return loss.detach()

    def fit_vae():
        losses = []
        for epoch in range(1, EPOCHS + 1):
            for batch in torch.randperm(n_fit, device=device, generator=generator).split(VAE_BATCH):
                losses.append(vae_update(batch, .012 * min(1., epoch / 6)))
        return losses

    vae_update(torch.arange(VAE_BATCH, device=device), .012 / 6)
    vae_updates = EPOCHS * (n_fit // VAE_BATCH)
    vae_losses = measure('vae_train', vae_updates, fit_vae, records, device)
    del optimizer, parameters
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def posterior_cache():
        means, logvars = [], []
        for start in range(0, n_fit, 48):
            stop = min(start + 48, n_fit)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                mu, logvar = model.encode(data[start:stop], states[start:stop] != 0, class_id[start:stop])
            means.append(mu)
            logvars.append(logvar)
        means, logvars = torch.cat(means), torch.cat(logvars)
        center = means.mean(0)
        scale = (means.var(0, unbiased=False) + logvars.exp().mean(0)).sqrt().clamp_min(.05)
        return means, (.5 * logvars).exp(), center, scale

    means, post_std, center, scale = measure('latent_cache', 0, posterior_cache, records, device)
    schedule = torch.cumprod(1. - definitions['cosine_beta_schedule'](1000), dim=0).to(device)
    torch.manual_seed(seed)
    train_rng = torch.Generator(device=device).manual_seed(seed)
    net = definitions['DiTTokenDenoiser'](WIDTH, TOKENS, len(classes), definitions['SinusoidalTimeEmbedding'](WIDTH)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=4e-4, fused=True)

    def dit_update(batch):
        eta = torch.randn((2, len(batch), TOKENS, WIDTH), device=device, generator=train_rng)
        t = torch.randint(len(schedule), (len(batch),), device=device, generator=train_rng)
        clean = (means[batch] + post_std[batch] * eta[0] - center) / scale
        alpha = schedule[t, None, None]
        latent = alpha.sqrt() * clean + (1. - alpha).sqrt() * eta[1]
        target = alpha.sqrt() * eta[1] - (1. - alpha).sqrt() * clean
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(net(latent, t, class_id[batch]), target)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optimizer.step()
        return loss.detach()

    def fit_dit():
        return [dit_update(batch) for _ in range(EPOCHS)
                for batch in torch.randperm(n_fit, device=device, generator=train_rng).split(DIT_BATCH)]

    dit_update(torch.arange(DIT_BATCH, device=device))
    dit_updates = EPOCHS * (n_fit // DIT_BATCH)
    dit_losses = measure('dit_train', dit_updates, fit_dit, records, device)
    if not torch.isfinite(torch.stack(vae_losses + dit_losses)).all() or (len(vae_losses), len(dit_losses)) != (vae_updates, dit_updates):
        raise FloatingPointError('训练步数或损失异常')
    timed = records[-3:]
    records.append({'stage': 'train_total', 'seconds': sum(v['seconds'] for v in timed),
                    'peak_gpu_mib': max(v['peak_gpu_mib'] for v in timed),
                    'peak_reserved_gpu_mib': max(v['peak_reserved_gpu_mib'] for v in timed),
                    'stage_start_gpu_mib': timed[0]['stage_start_gpu_mib'], 'updates': vae_updates + dit_updates})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=OUTPUTS / 'min10-natural/preprocessing/liu2023/full/TrainingReal.h5ad')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-id', required=True, help='CUDA_VISIBLE_DEVICES 中唯一可见的 nvidia-smi GPU UUID')
    parser.add_argument('--sizes', type=int, nargs='+', default=SIZES, help='按升序指定天然区域规模')
    args = parser.parse_args()
    if min(args.sizes) < 1 or list(args.sizes) != sorted(set(args.sizes)):
        parser.error('--sizes 必须是严格递增的正整数')
    require_environment()
    output = check_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    csv_path, protocol_path = (output / name for name in ('training_runs.csv', 'training_protocol.json'))
    if csv_path.exists() or protocol_path.exists():
        raise FileExistsError('请为本次测量指定新的输出目录')
    import os
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu_id or not args.gpu_id.startswith('GPU-') or torch.cuda.device_count() != 1:
        raise ValueError('CUDA_VISIBLE_DEVICES 必须只含 --gpu-id 指定的实体 GPU UUID')
    torch.set_num_threads(8)
    device = torch.device('cuda:0')
    gpu = gpu_snapshot(args.gpu_id)
    definitions, init_code = source_definitions()
    start = time.perf_counter()
    matrix, class_index, classes, var_names, input_metadata = read_source(args.training, args.sizes)
    load_seconds = time.perf_counter() - start
    print(f'固定训练矩阵 {matrix.shape}，源读取 {load_seconds:.1f} 秒', flush=True)
    permutation = np.random.default_rng(SEED).permutation(matrix.shape[1])
    selection = {count: np.sort(permutation[:count]) for count in args.sizes}
    run_rng = np.random.default_rng(SEED + 1)
    condition = []
    protocol = {
        '输入': str(args.training), **input_metadata, '运行环境': sys.prefix,
        'PyTorch版本': str(torch.__version__), 'CUDA版本': torch.version.cuda, '设备': gpu,
        '区域尺度': list(args.sizes), '训练细胞数': CELLS, '重复数': REPEATS, '固定划分与区域随机种子': SEED,
        '训练重复随机种子': [SEED + i for i in range(REPEATS)], '区域尺度顺序随机种子': SEED + 1,
        '区域抽取': '对天然区域轴生成固定无放回随机排列，各尺度取前 N 项再恢复原始轴顺序。全轴保留原始顺序。',
        '区域名称SHA256': {count: hashlib.sha256('\n'.join(var_names[columns]).encode()).hexdigest()
                       for count, columns in selection.items()},
        '训练细胞抽取': '先按原方法分 Subclass 留出 10% 内部验证，再从内部训练集按 Subclass 比例固定抽取细胞。',
        '每阶段优化epoch数': EPOCHS, 'VAE批大小': VAE_BATCH, 'DiT批大小': DIT_BATCH,
        'VAE每轮步数': CELLS // VAE_BATCH, 'DiT每轮步数': CELLS // DIT_BATCH,
        'VAE每步抽样解码区域数': DECODE_REGIONS, 'VAE解码区域抽样': '有放回',
        'VAE模型': '发布版 PerceiverZOIB，四状态分类 NLL、连续 Beta NLL 和前两个 KL 预热轮次；BF16 autocast。',
        'VAE优化器': 'fused AdamW，主网络 4e-4，类型区域参数 9e-5，主网络梯度裁剪 5。',
        'DiT模型': '发布版 DiT-adaLN-Zero，固定 1,000 步 cosine 扩散日程，FP32 v 预测 MSE。',
        'DiT优化器': 'fused AdamW，学习率 4e-4，梯度裁剪 2。',
        '模型维数': {'潜token数': TOKENS, '宽度': WIDTH, '编码区域分块': BLOCK},
        '预热': '每尺度每次重复在 VAE 和 DiT 计时前各执行一次同尺寸优化更新；不计入优化段计时和步数。',
        '计时': '各段前后同步 CUDA；train_total 是 vae_train、latent_cache 和 dit_train 之和，显存取三段最大值。',
        '计时范围': {'data_to_gpu': 'CPU 内存中的已抽取源矩阵按批次选列、传输及四状态编码',
                   'vae_init': '发布版 Subclass—区域参数统计初始化', 'vae_train': '全输入区域前向编码、抽样区域解码和优化',
                   'latent_cache': '所有训练细胞后验编码与潜变量归一化统计', 'dit_train': '缓存潜变量上的条件扩散优化'},
        '范围限制': '短预算单候选重训。验证、检查点读写、源 H5AD 读取、模块构造、Copula 残差与载荷拟合及强度选模均在 train_total 之外。',
        'Copula未测原因': '完整拟合需要全边界变换、分距离附近区域对采样及验证强度选模；未对嵌套轴移植这些阶段。',
        '一次性源读取秒': load_seconds,
        '显存': 'MiB，PyTorch CUDA 分配器的训练进程张量峰值；另存进程保留显存和计时段起点张量显存。',
        '共享GPU条件': '记录每次实验前后的整卡瞬时状态，运行时有其他服务器进程，数据为共享环境下的实测。',
        'CPU线程数': 8, '各次整卡状态': condition,
        '源码SHA256': {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
                   for name in ('simDNAm/模型.ipynb', 'simDNAm/训练.ipynb', 'evaluate/任务三/simdnam_training.py')},
    }
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        run_order = 0
        for repeat in range(1, REPEATS + 1):
            for count in map(int, run_rng.permutation(args.sizes)):
                run_order += 1
                seed = SEED + repeat - 1
                torch.cuda.empty_cache()
                before = gpu_snapshot(args.gpu_id)
                print(f'开始第 {run_order} 次实验，{count} 区域，重复 {repeat}', flush=True)
                records = benchmark(matrix, selection[count], class_index, classes, definitions, init_code, seed, device)
                after = gpu_snapshot(args.gpu_id)
                condition.append({'regions': count, 'repeat': repeat, 'before': before, 'after': after})
                writer.writerows(dict(record, regions=count, repeat=repeat, cells=CELLS, seed=seed, run_order=run_order)
                                 for record in records)
                stream.flush()
                protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
                total = records[-1]
                print(f"完成 {count} 区域，训练 {total['seconds']:.3f} 秒，峰值显存 {total['peak_gpu_mib']:.1f} MiB", flush=True)


if __name__ == '__main__':
    main()
