"""加载基线 Notebook，并为命令行入口准备输入和保存结果。"""
import json
from uuid import uuid4

from baseline.common import parse_arguments
from data.paths import PROJECT


def load_model(method, function):
    import nbformat

    path = PROJECT / 'baseline' / method / 'model.ipynb'
    scope = {}
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type == 'code':
            exec(compile(cell.source, str(path), 'exec'), scope)
    return scope[function]


def save_sample(values, target_obs, var, directory):
    import anndata as ad
    import numpy as np

    from data.baseline import clip_generated_matrix

    clipped, report = clip_generated_matrix(values)
    if clipped.shape != (len(target_obs), len(var)):
        raise ValueError('生成矩阵形状与目标细胞及完整区域轴不一致')
    report['形状'] = list(clipped.shape)
    report['零比例'] = float(np.count_nonzero(clipped == 0) / clipped.size)
    report['一比例'] = float(np.count_nonzero(clipped == 1) / clipped.size)
    report['区间内部比例'] = float(1 - report['零比例'] - report['一比例'])
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'data.h5ad'
    partial = output.with_name(f'.{output.name}.{uuid4().hex}.partial')
    ad.AnnData(clipped, obs=target_obs.copy(), var=var.copy()).write_h5ad(partial, compression='lzf')
    partial.replace(output)
    (directory / 'clipping.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(directory.name, report, flush=True)
    return output


def run_model(method, function, *, neural=False):
    args = parse_arguments(method, neural=neural, reference=False)
    settings = {'device': args.device} if neural else {}
    return run_notebook_model(method, function, args.training, args.target, args.output, args.seed, **settings)


def run_notebook_model(method, function, training, target, output, seed, *, threads=8, **settings):
    import anndata as ad
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from data.baseline import dense32, prepare_imputed_training

    if (output / 'data.h5ad').resolve() in {training.resolve(), target.resolve()}:
        raise ValueError('输出路径不能覆盖输入')
    filled_path, target_obs, _ = prepare_imputed_training(
        training, target, training.parent / 'imputed_baselines')
    filled = ad.read_h5ad(filled_path)
    labels, mapping = pd.factorize(filled.obs['Subclass'].astype(str), sort=True)
    targets = target_obs['Subclass'].astype(str)
    codes = mapping.get_indexer(targets)
    obs = pd.DataFrame({'Subclass': targets.to_numpy(), 'origin': 'Synthetic'},
                       index=[f'synthetic_{i + 1:06d}' for i in range(len(targets))])
    generate = load_model(method, function)
    with threadpool_limits(limits=threads):
        values = generate(dense32(filled.X), labels, codes, seed=seed, **settings)
    return save_sample(values, obs, filled.var, output)
