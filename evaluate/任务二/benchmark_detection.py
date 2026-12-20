"""在同一带已知差异的有界甲基化矩阵上比较 Welch 检验和 Mann–Whitney U 检验。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import anndata as ad
from numba import njit
import numpy as np
import pandas as pd
from scipy import special, stats

from data.evaluation import dense_block, natural_region_count, read_labels, validate_region_axis
from data.paths import check_output, matrix_path, require_environment
from evaluate.任务二.spike_in import (
    DMR_EFFECTS, DMR_MINIMUM_OBS, DMR_REPEATS, observed_moments, score_spikes,
    split_groups, welch_parameters,
)


SEED = 42
SIZES = (20, 40, 60, 80, 100)
MIN_COMMON_WINDOWS = 100
METHODS = ("真实留出", "条件Gaussian", "DiT", "Independent ZOIB", "PCA-GMM")
ALGORITHMS = ("Welch", "Mann–Whitney U")


@njit(cache=True)
def mann_whitney_normal(treatment, control):
    """给定有限观测的平均秩，校正合并样本并列秩和连续性。"""
    z = np.zeros(treatment.shape[1])
    signs = np.zeros(treatment.shape[1])
    for column in range(treatment.shape[1]):
        a = treatment[:, column]
        b = control[:, column]
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        n1, n2 = len(a), len(b)
        values = np.concatenate((a, b))
        order = np.argsort(values)
        n = len(values)
        ties = rank_sum = 0.
        start = 0
        while start < n:
            end = start + 1
            while end < n and values[order[end]] == values[order[start]]:
                end += 1
            tie_count = end - start
            ties += tie_count**3 - tie_count
            rank_sum += ((start + 1. + end) / 2.) * np.sum(order[start:end] < n1)
            start = end
        u_minus_mean = rank_sum - n1 * (n1 + n2 + 1.) / 2.
        signs[column] = np.sign(u_minus_mean)
        variance = n1 * n2 * (n + 1. - ties / (n * (n - 1.))) / 12.
        if variance > 0.:
            z[column] = max(abs(u_minus_mean) - .5, 0.) / np.sqrt(variance)
    return z, signs


def feasible_panel(treatment, control):
    n1, mean, v1 = observed_moments(treatment)
    n2, _, v2 = observed_moments(control)
    _, _, variance = observed_moments(np.concatenate((treatment, control)))
    scale = np.sqrt(variance)
    return ((n1 >= DMR_MINIMUM_OBS) & (n2 >= DMR_MINIMUM_OBS) &
            np.isfinite(scale) & (scale > 0.) & (v1 + v2 > 0.) &
            (scale <= np.minimum(mean, 1. - mean) + 1e-12))


def inject(treatment, control, directions, strength):
    """通过向 0 或 1 的仿射混合实现指定的有限观测均值移动。"""
    _, mean, _ = observed_moments(treatment)
    _, _, variance = observed_moments(np.concatenate((treatment, control)))
    scale = np.sqrt(variance)
    shift = strength * scale
    up = np.divide(shift, 1. - mean, out=np.zeros_like(shift), where=directions > 0)
    down = np.divide(shift, mean, out=np.zeros_like(shift), where=directions < 0)
    modified = treatment * (1. - np.clip(up + down, 0., 1.)) + np.clip(up, 0., 1.)
    if not np.array_equal(np.isfinite(treatment), np.isfinite(modified)):
        raise ValueError("注入改变了观测掩码")
    _, actual, _ = observed_moments(modified)
    error = float(np.max(np.abs((actual - mean) / scale - strength * directions)))
    if error > 1e-9:
        raise ValueError(f"实际标准化差异偏离了注入目标 {error}")
    return modified, error


def group_indices(sources, class_index, repeat):
    rng = np.random.default_rng([SEED, class_index, repeat, 7203])
    left, right = split_groups(sources, len(sources), rng)
    return rng.permutation(left), rng.permutation(right)


def make_panel(values, groups, sizes):
    common = np.ones(next(iter(values.values())).shape[1], dtype=bool)
    for name, matrix in values.items():
        for left, right in groups[name]:
            for size in sizes:
                common &= feasible_panel(matrix[left[:size]], matrix[right[:size]])
    return common


def score_panel(scenario, label, mode, sizes, axis, values, groups, class_index, common):
    if common.sum() < MIN_COMMON_WINDOWS:
        raise ValueError(f"{scenario} {label} {mode} 的共同可检窗口不足 {MIN_COMMON_WINDOWS}")
    regions = axis[common]
    values = {name: matrix[:, common] for name, matrix in values.items()}
    results, truths = [], []
    for repeat in range(DMR_REPEATS):
        rng = np.random.default_rng([SEED, class_index, repeat, 6101 if mode == "全量" else 6102])
        targets = rng.choice(len(regions), round(.05 * len(regions)), replace=False)
        directions = np.zeros(len(regions), dtype=np.int8)
        directions[targets[::2]] = 1
        directions[targets[1::2]] = -1
        truths.append(pd.DataFrame({"场景": scenario, "Subclass": label, "面板": mode, "重复": repeat+1,
                                    "窗口": regions[targets], "方向": directions[targets]}))
        for name, matrix in values.items():
            left, right = groups[name][repeat]
            for size in sizes:
                treatment, control = matrix[left[:size]], matrix[right[:size]]
                strengths = DMR_EFFECTS if mode == "全量" else (0.0, 0.6)
                for strength in strengths:
                    truth = directions if strength else np.zeros_like(directions)
                    modified, error = inject(treatment, control, truth, strength)
                    pooled = np.concatenate((modified, control))
                    effect, se, dof, valid = welch_parameters(
                        pooled, np.arange(len(modified)), np.arange(len(modified), len(pooled)))
                    # 注入后遇到两组均为常数时，分别处理相同值与完全分离值。
                    _, t_mean, t_var = observed_moments(modified)
                    _, c_mean, c_var = observed_moments(control)
                    constant = (t_var + c_var) <= np.finfo(np.float64).eps**2
                    if not (valid | constant).all():
                        raise ValueError("公共面板出现未定义的 Welch 统计量")
                    p = np.ones(len(regions))
                    p[valid] = 2. * stats.t.sf(np.abs(effect[valid] / se[valid]), dof[valid])
                    p[constant & (t_mean != c_mean)] = 0.
                    estimate = np.where(constant, np.sign(t_mean - c_mean), effect)
                    rank_z, rank_sign = mann_whitney_normal(modified, control)
                    context = {"场景": scenario, "来源": name, "Subclass": label, "面板": mode, "重复": repeat+1,
                               "每组目标细胞数": min(len(treatment), len(control)),
                               "处理细胞数": len(treatment), "对照细胞数": len(control),
                               "候选窗口数": len(axis), "共同窗口数": len(regions), "效应SD": strength, "最大注入误差": error}
                    for method, (pvalues, signed) in zip(ALGORITHMS, ((p, estimate), (2. * special.ndtr(-rank_z), rank_sign))):
                        results.append({**context, "算法": method, **score_spikes(pvalues, signed, truth)})
    universe = pd.DataFrame({"场景": scenario, "Subclass": label, "面板": mode, "窗口": regions})
    return results, truths, universe


def evaluate_scenario(scenario, paths, output, *, match_baseline_masks=False):
    if tuple(paths) != METHODS:
        raise ValueError(f"数据来源及顺序须为 {METHODS}")
    with ExitStack() as stack:
        matrices = {}
        for name, path in paths.items():
            item = ad.read_h5ad(path)
            stack.callback(item.file.close)
            if hasattr(item.X, "toarray"):
                item.X = item.X.toarray()
            matrices[name] = item
        real = matrices[METHODS[0]]
        if natural_region_count(real.var_names) != real.n_vars:
            raise ValueError("真实留出须为天然区域轴")
        labels = {}
        for name, item in matrices.items():
            validate_region_axis(real, item)
            if not item.obs_names.is_unique:
                raise ValueError(f"{name} 细胞 ID 重复")
            rows = np.arange(item.n_obs)
            labels[name] = read_labels(item, rows)
        counts = pd.Series(labels[METHODS[0]]).value_counts().sort_index()
        for name, lab in labels.items():
            if not pd.Series(lab).value_counts().sort_index().equals(counts):
                raise ValueError(f"{name} 的总细胞数或 Subclass 配额不匹配")
        subclasses = sorted(counts[counts >= 40].index, key=lambda label: (-counts.loc[label], label))[:3]
        if not subclasses:
            raise ValueError("没有足够大的 Subclass")
        rows_out, truths_out, universe_out, grid_checks = [], [], [], []
        for class_index, label in enumerate(subclasses):
            rng = np.random.default_rng([SEED, class_index, 4192])
            columns = np.sort(rng.choice(real.n_vars, min(real.n_vars, 10000), replace=False))
            values, groups = {}, {}
            for name, item in matrices.items():
                rows = np.flatnonzero(labels[name] == label)
                block = dense_block(item, rows, columns)
                finite = np.isfinite(block)
                if np.isinf(block).any() or ((block[finite] < 0.) | (block[finite] > 1.)).any():
                    raise ValueError(f"{name} 含有无穷值或超出 [0, 1] 的甲基化比例")
                values[name] = block
                source = (item.obs["source_dataset"].iloc[rows].astype("string").fillna("").to_numpy(dtype=str)
                          if "source_dataset" in item.obs else np.full(len(rows), ""))
                groups[name] = [group_indices(source, class_index, j) for j in range(DMR_REPEATS)]
            if match_baseline_masks:
                observed = np.isfinite(values["条件Gaussian"])
                for name in ("Independent ZOIB", "PCA-GMM"):
                    if not np.isfinite(values[name]).all():
                        raise ValueError(f"{name} 原评估矩阵须为全覆盖")
                    masked_name = f"{name}（匹配掩码）"
                    values[masked_name] = np.where(observed, values[name], np.nan)
                    groups[masked_name] = groups["条件Gaussian"]
            full = int(counts.loc[label])
            designs = [("全量", (full,), make_panel(values, groups, (full,)))]
            if class_index == 0 and not match_baseline_masks:
                smallest = min(min(len(a), len(b)) for pairs in groups.values() for a, b in pairs)
                available = tuple(n for n in SIZES if n <= smallest)
                for offset in range(len(available)):
                    sizes = available[offset:]
                    common = make_panel(values, groups, sizes)
                    grid_checks.append({"每组细胞数": sizes, "共同窗口数": int(common.sum())})
                    if common.sum() >= MIN_COMMON_WINDOWS:
                        designs.append(("样本量", sizes, common))
                        break
            for mode, sizes, common in designs:
                result, truth, universe = score_panel(scenario, label, mode, sizes, real.var_names[columns],
                                                       values, groups, class_index, common)
                rows_out.extend(result)
                truths_out.extend(truth)
                universe_out.append(universe)
                print(scenario, label, mode, len(universe), flush=True)
    repeats = pd.DataFrame(rows_out)
    output.mkdir(parents=True, exist_ok=True)
    repeats.to_csv(output / "逐次指标.csv", index=False)
    pd.concat(truths_out, ignore_index=True).to_csv(output / "注入真值.csv.gz", index=False)
    pd.concat(universe_out, ignore_index=True).to_csv(output / "共同窗口.csv.gz", index=False)
    protocol = {"种子": SEED, "重复每亚类": DMR_REPEATS, "亚类": subclasses, "天然窗口数": real.n_vars,
                "输入": paths, "主要效应SD": .6, "分组每窗最少观测": DMR_MINIMUM_OBS,
                "全量效应SD": list(DMR_EFFECTS), "样本量名义网格": list(SIZES),
                "样本量资格检查": grid_checks, "最少共同窗口": MIN_COMMON_WINDOWS,
                "样本量达标": {"定向召回率": .8, "经验FDR": .05}, "检验BH阈值": .05,
                "算法": list(ALGORITHMS), "注入": "处理组向边界做仿射混合，固定缺失，真值共用",
                "基线观测掩码": "同时评估原覆盖率与按亚类行顺序移植的条件 Gaussian 掩码"
                if match_baseline_masks else "原生成覆盖率",
                "共同窗口": "同一场景与面板按参评来源、分组与样本量取交集，要求正负1 SD 均可注入"}
    (output / "协议.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--match-baseline-masks", action="store_true")
    args = parser.parse_args()
    require_environment()
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))[args.scenario]
    paths = {key: str(matrix_path(value)) for key, value in inputs.items()}
    evaluate_scenario(args.scenario, paths, check_output(args.output / args.scenario),
                      match_baseline_masks=args.match_baseline_masks)


if __name__ == "__main__":
    main()
