"""在固定天然窗口注入已知的标准化差异并评估检出。"""
import numpy as np
import pandas as pd
from scipy import stats

from data.evaluation import dense_block


DMR_EFFECTS = (0.0, 0.3, 0.6, 1.0)
DMR_REPEATS = 5
DMR_MINIMUM_OBS = 10
DMR_METRICS = ["有方向召回率", "实测FDR"]


def observed_moments(values):
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    mean = np.divide(np.where(finite, values, 0).sum(axis=0), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    squares = np.square(np.where(finite, values - mean, 0)).sum(axis=0)
    var = np.divide(squares, count - 1, out=np.full(count.shape, np.nan), where=count > 1)
    return count, mean, var


def split_groups(sources, count, rng):
    """在来源内分组，并将每个来源的余数交替给两个组。"""
    selected = rng.permutation(len(sources))[:count]
    treatment, control = [], []
    for source in np.unique(sources[selected]):
        positions = selected[sources[selected] == source]
        cut = (len(positions) + int(len(treatment) < len(control))) // 2
        treatment.extend(positions[:cut])
        control.extend(positions[cut:])
    return treatment, control


def welch_parameters(values, treatment, control):
    n1, m1, v1 = observed_moments(values[treatment])
    n2, m2, v2 = observed_moments(values[control])
    _, _, var = observed_moments(values[np.r_[treatment, control]])
    scale = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1, e2 = v1 / n1, v2 / n2
        error = e1 + e2
        dof = error**2 / (e1**2 / (n1 - 1) + e2**2 / (n2 - 1))
        delta, se = (m1 - m2) / scale, np.sqrt(error) / scale
    valid = ((n1 >= DMR_MINIMUM_OBS) & (n2 >= DMR_MINIMUM_OBS) &
             np.isfinite(delta) & np.isfinite(se) & (se > 0) & np.isfinite(dof) & (dof > 0))
    return delta, se, dof, valid


def score_spikes(p_values, effects, directions):
    discoveries = stats.false_discovery_control(p_values) <= 0.05
    truth = directions != 0
    correct = discoveries & truth & (np.sign(effects) == directions)
    false = discoveries & ~truth
    return {"注入区域数": int(truth.sum()), "检出区域数": int(discoveries.sum()),
            "同方向检出数": int(correct.sum()), "假发现数": int(false.sum()),
            "有方向召回率": correct.sum() / truth.sum() if truth.any() else np.nan,
            "实测FDR": false.sum() / max(int(discoveries.sum()), 1)}


def differential_methylation(datasets, rows, labels, natural_count, output, seed):
    names = list(labels)
    real = names[0]
    counts = {label: min(int(np.sum(values == label)) for values in labels.values())
              for label in np.unique(labels[real])}
    subclasses = sorted((label for label, count in counts.items() if count >= 40),
                        key=lambda label: (-np.sum(labels[real] == label), label))[:3]
    if not subclasses:
        raise ValueError("差异甲基化评估至少需要一个各数据集均有 40 个细胞的 Subclass")

    results, truth_tables, universes = [], [], []
    for index, label in enumerate(subclasses):
        count = counts[label]
        rng = np.random.default_rng([seed, index])
        regions = np.sort(rng.choice(natural_count, min(natural_count, 10000), replace=False))
        parameters = {}
        common = np.ones(len(regions), dtype=bool)
        for name_index, name in enumerate(names):
            item = datasets[name]
            selected = rows[name][labels[name] == label]
            values = dense_block(item, selected, regions)
            sources = (item.obs["source_dataset"].iloc[selected].astype("string").fillna("").to_numpy(dtype=str)
                       if "source_dataset" in item.obs else np.full(len(selected), ""))
            for repeat in range(DMR_REPEATS):
                split_rng = np.random.default_rng([seed, index, name_index, repeat])
                treatment, control = split_groups(sources, count, split_rng)
                delta, se, dof, valid = welch_parameters(values, treatment, control)
                parameters[name, repeat] = (delta, se, dof)
                common &= valid
        region_names = datasets[real].var_names[regions[common]]
        if len(region_names) < 2:
            raise ValueError(f"{label} 缺少各数据集及各次分组共有的可检验区域")
        universes.append(pd.DataFrame({"Subclass": label, "区域": region_names}))
        for repeat in range(DMR_REPEATS):
            directions = np.zeros(len(region_names), dtype=np.int8)
            n_spikes = max(2, round(0.05 * len(directions)))
            targets = rng.choice(len(directions), n_spikes, replace=False)
            directions[targets[::2]] = 1
            directions[targets[1::2]] = -1
            truth_tables.append(pd.DataFrame({"Subclass": label, "重复": repeat + 1,
                                              "区域": region_names[targets], "方向": directions[targets]}))
            for name in names:
                delta, se, dof = (values[common] for values in parameters[name, repeat])
                for strength in DMR_EFFECTS:
                    # 给处理组有限观测加同一常数只改变均值，方差和缺失位置保持原样。
                    estimates = delta + strength * directions
                    p_values = 2 * stats.t.sf(np.abs(estimates / se), dof)
                    truth = directions if strength else np.zeros_like(directions)
                    results.append({"方法": name, "Subclass": label, "重复": repeat + 1,
                                    "细胞数": count, "共同比较区域数": len(region_names), "效应大小": strength,
                                    **score_spikes(p_values, estimates, truth)})
        print(f"差异甲基化完成 {label}，每组约 {count // 2} 个细胞，共同比较区域 {len(region_names)}", flush=True)

    repeats = pd.DataFrame(results)
    repeats.to_csv(output / "dmr_repeats.csv", index=False)
    pd.concat(truth_tables, ignore_index=True).to_csv(output / "dmr_truth.csv", index=False)
    pd.concat(universes, ignore_index=True).to_csv(output / "dmr_regions.csv", index=False)
    summary = repeats.groupby(["方法", "效应大小"], sort=False, as_index=False)[DMR_METRICS].mean()
    summary.to_csv(output / "dmr_summary.csv", index=False)
    return summary, {label: counts[label] for label in subclasses}
