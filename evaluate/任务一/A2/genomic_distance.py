"""同亚类内天然区域的距离分层共甲基化曲线误差。"""
import re

import numpy as np
import pandas as pd

from data.evaluation import dense_block, read_labels


DISTANCE_ERROR_COLUMN = "距离分层共甲基化误差"
DISTANCES = ((1, 1), (2, 5), (6, 10), (11, 50), (51, 200), (500, 1000))
PAIRS_PER_BIN = 3000
MIN_COMMON_PAIRS = 300
MIN_CELLS = 100
MIN_JOINT_OBSERVATIONS = 30


def autosome_grid(axis, autosome_count):
    """匹配常染色体上对齐的 10 kb 窗口。"""
    grid = np.full((autosome_count + 1, 25000), -1, dtype=np.int32)
    chromosomes = np.zeros(len(axis), dtype=np.int32)
    positions = np.zeros(len(axis), dtype=np.int32)
    pattern = re.compile(r"chr([1-9]\d*)_(\d+)_(\d+)")
    for index, name in enumerate(axis):
        match = pattern.fullmatch(name)
        if match is None:
            continue
        chromosome, start, end = map(int, match.groups())
        position, offset = divmod(start - 1, 10000)
        if chromosome <= autosome_count and end - start == 9999 and offset == 0 and 0 <= position < grid.shape[1]:
            chromosomes[index], positions[index] = chromosome, position
            grid[chromosome, position] = index
    return grid, chromosomes, positions


def mouse_autosome_grid(axis):
    return autosome_grid(axis, 19)


def sample_distance_pairs(eligible, grid, chromosomes, positions, rng):
    pool = np.flatnonzero(eligible)
    panels = []
    for lower, upper in DISTANCES:
        codes = np.empty(0, dtype=np.int64)
        for _ in range(10):
            left = rng.choice(pool, size=8 * PAIRS_PER_BIN)
            right_position = positions[left] + rng.integers(lower, upper + 1, size=len(left))
            inside = right_position < grid.shape[1]
            left = left[inside]
            right = grid[chromosomes[left], right_position[inside]]
            found = right >= 0
            left, right = left[found], right[found]
            selected = eligible[right]
            codes = np.union1d(codes, left[selected] * len(eligible) + right[selected])
            if len(codes) >= 2 * PAIRS_PER_BIN:
                break
        if len(codes) < MIN_COMMON_PAIRS:
            return None
        chosen = np.sort(rng.choice(codes, size=min(PAIRS_PER_BIN, len(codes)), replace=False))
        panels.append(np.column_stack([chosen // len(eligible), chosen % len(eligible)]))
    return panels


def pearson_by_pair(values, pairs):
    """逐区域对在共同观测细胞上计算带符号 Pearson。"""
    scores = np.full(len(pairs), np.nan)
    for start in range(0, len(pairs), 512):
        stop = min(start + 512, len(pairs))
        left, right = (values[:, pairs[start:stop, column]] for column in (0, 1))
        complete = np.isfinite(left) & np.isfinite(right)
        counts = complete.sum(axis=0)
        divisor = np.maximum(counts, 1)
        left_mean = np.where(complete, left, 0).sum(axis=0) / divisor
        right_mean = np.where(complete, right, 0).sum(axis=0) / divisor
        x = np.where(complete, left - left_mean, 0)
        y = np.where(complete, right - right_mean, 0)
        scale = np.sqrt(np.square(x).sum(axis=0) * np.square(y).sum(axis=0))
        left_variable = np.where(complete, left, -np.inf).max(axis=0) > np.where(complete, left, np.inf).min(axis=0)
        right_variable = np.where(complete, right, -np.inf).max(axis=0) > np.where(complete, right, np.inf).min(axis=0)
        valid = (counts >= MIN_JOINT_OBSERVATIONS) & left_variable & right_variable & (scale > 0)
        np.divide((x * y).sum(axis=0), scale, out=scores[start:stop], where=valid)
    return scores.clip(-1, 1)


def genomic_distance_error(datasets, rows, methods, natural_count, *, seed, excluded_pairs_csv=None,
                           match_source=True, min_cells=MIN_CELLS, autosome_count=19, pair_details=None):
    training, heldout = datasets["训练参照"], datasets["真实数据"]
    protocol = {"有效亚类": {}, "未评分亚类": {}, "距离层（kb）": [[a * 10, b * 10] for a, b in DISTANCES],
                "每层最多区域对数": PAIRS_PER_BIN, "每层最少共同区域对数": MIN_COMMON_PAIRS,
                "每对最少共同观测细胞数": MIN_JOINT_OBSERVATIONS, "排除的选模区域对数": {}, "分层结果": [],
                "参照抽样": "与留出来源配额一致" if match_source else "从训练组按亚类等量抽样",
                "参照来源配额": {}, "最少留出细胞数": min_cells, "常染色体数": autosome_count}
    summary = pd.DataFrame({"方法": methods, DISTANCE_ERROR_COLUMN: np.nan})
    labels = {name: read_labels(datasets[name], rows[name]) for name in ["训练参照", "真实数据", *methods]}
    counts = pd.Series(labels["训练参照"]).value_counts()
    ranked = sorted(counts.index, key=lambda name: (-counts[name], name))
    classes = [name for name in ranked if (labels["真实数据"] == name).sum() >= min_cells][:3]
    if not classes or training is heldout or any("source_dataset" not in item.obs for item in (training, heldout)):
        protocol["未评分原因"] = f"缺少可独立分样的真实训练参照、来源标签或至少 {min_cells} 个留出细胞的亚类"
        return summary, protocol

    rng = np.random.default_rng(seed)
    axis = training.var_names[:natural_count]
    grid, chromosomes, positions = autosome_grid(axis, autosome_count)
    excluded = np.empty(0, dtype=np.int64)
    if excluded_pairs_csv is not None:
        tuning = pd.read_csv(excluded_pairs_csv, usecols=["区域1", "区域2"])
        indices = axis.get_indexer(tuning[["区域1", "区域2"]].to_numpy().ravel()).reshape(-1, 2)
        indices = np.sort(indices[(indices >= 0).all(axis=1)], axis=1)
        excluded = indices[:, 0].astype(np.int64) * natural_count + indices[:, 1]

    training_source = training.obs["source_dataset"].iloc[rows["训练参照"]].astype(str).to_numpy()
    heldout_source = heldout.obs["source_dataset"].iloc[rows["真实数据"]].astype(str).to_numpy()
    results = []
    for name in classes:
        heldout_mask = labels["真实数据"] == name
        n = int(heldout_mask.sum())
        synthetic_masks = {method: labels[method] == name for method in methods}
        if any(mask.sum() != n for mask in synthetic_masks.values()):
            protocol["未评分亚类"][name] = "合成与真实留出细胞数不一致"
            continue
        training_mask = labels["训练参照"] == name
        pool = rows["训练参照"][training_mask]
        source_pools, quotas = [pool], [n]
        if match_source:
            sources, quotas = np.unique(heldout_source[heldout_mask], return_counts=True)
            source_pools = [pool[training_source[training_mask] == source] for source in sources]
        if any(len(pool) < quota for pool, quota in zip(source_pools, quotas)) or training_mask.sum() - n < 2:
            protocol["未评分亚类"][name] = "独立真实参照的同来源配额不足" if match_source else "训练参照细胞数不足"
            continue
        reserved = np.sort(np.concatenate([rng.choice(pool, quota, replace=False) for pool, quota in zip(source_pools, quotas)]))
        panel_rows = np.setdiff1d(pool, reserved)

        eligible = chromosomes > 0
        for start in range(0, natural_count, 2048):
            stop = min(start + 2048, natural_count)
            values = dense_block(training, panel_rows, slice(start, stop))
            observed = np.isfinite(values)
            covered = observed.sum(axis=0) >= 0.5 * len(panel_rows)
            variable = np.where(observed, values, -np.inf).max(axis=0) > np.where(observed, values, np.inf).min(axis=0)
            eligible[start:stop] &= covered & variable
        panels = sample_distance_pairs(eligible, grid, chromosomes, positions, rng) if eligible.any() else None
        if panels is None:
            protocol["未评分亚类"][name] = "至少一个距离层的可抽样天然区域对不足"
            continue

        pairs = np.vstack(panels)
        columns, inverse = np.unique(pairs, return_inverse=True)
        local_pairs = inverse.reshape(pairs.shape)
        real = dense_block(heldout, rows["真实数据"][heldout_mask], columns)
        independent = dense_block(training, reserved, columns)
        shuffled = real.copy()
        for column in shuffled.T:
            observed = np.isfinite(column)
            column[observed] = rng.permutation(column[observed])
        coefficients = {"真实留出": pearson_by_pair(real, local_pairs),
                        "独立真实分样": pearson_by_pair(independent, local_pairs),
                        "真实逐列打乱": pearson_by_pair(shuffled, local_pairs)}
        coefficients.update({method: pearson_by_pair(dense_block(datasets[method], rows[method][mask], columns), local_pairs)
                             for method, mask in synthetic_masks.items()})
        canonical = np.sort(pairs, axis=1)
        blocked = np.isin(canonical[:, 0].astype(np.int64) * natural_count + canonical[:, 1], excluded)
        common = np.logical_and.reduce([np.isfinite(score) for score in coefficients.values()]) & ~blocked
        boundaries = np.cumsum([len(panel) for panel in panels[:-1]])
        masks = np.split(common, boundaries)
        common_counts = [int(mask.sum()) for mask in masks]
        if min(common_counts) < MIN_COMMON_PAIRS:
            protocol["未评分亚类"][name] = "至少一个距离层的共同有效区域对不足"
            continue

        if pair_details is not None:
            distance_bin = np.repeat(np.arange(len(panels)), [len(panel) for panel in panels])
            pair_details.append(pd.DataFrame({
                "subclass": name, "distance_bin": distance_bin[common],
                "chromosome": chromosomes[pairs[common, 0]],
                "left": axis[pairs[common, 0]], "right": axis[pairs[common, 1]],
                **{method: score[common] for method, score in coefficients.items()},
            }))

        protocol["有效亚类"][name] = n
        sources, counts = np.unique(training.obs["source_dataset"].iloc[reserved].astype(str), return_counts=True)
        protocol["参照来源配额"][name] = dict(zip(sources.tolist(), counts.tolist()))
        protocol["排除的选模区域对数"][name] = int(blocked.sum())
        curves = {}
        for method, score in coefficients.items():
            means = [float(values[mask].mean()) for values, mask in zip(np.split(score, boundaries), masks)]
            curves[method] = np.asarray(means[:-1]) - means[-1]
            protocol["分层结果"].append({"亚类": name, "方法": method, "共同有效区域对数": common_counts,
                                         "各层平均 Pearson": means})
        real_curve = curves.pop("真实留出")
        errors = {method: float(np.abs(curve - real_curve).mean()) for method, curve in curves.items()}
        results.append(errors)

    if results:
        averages = pd.DataFrame(results).mean()
        summary[DISTANCE_ERROR_COLUMN] = summary["方法"].map(averages)
        protocol["对照误差"] = {name: float(averages[name]) for name in ("独立真实分样", "真实逐列打乱")}
    return summary, protocol
