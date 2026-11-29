"""统一评估的数据读取和真实参照预处理。"""

import re

import numpy as np


def natural_region_count(axis):
    """识别历史文件的复制尾列。天然区域轴使用全部列。"""
    copied = np.flatnonzero([re.fullmatch(r".+__duplicate_\d+", str(name)) is not None for name in axis])
    if not len(copied):
        return len(axis)
    start = int(copied[0])
    if start == 0 or not np.array_equal(copied, np.arange(start, len(axis))):
        raise ValueError("历史复制区域必须连续位于区域轴末尾")
    return start


def validate_region_axis(real, item):
    """评估区域轴必须逐列对应。"""
    real_axis, item_axis = real.var_names, item.var_names
    if not item_axis.equals(real_axis):
        raise ValueError("输入数据的区域名称或顺序与真实数据不一致")


def sample_rows(item, count, seed=42):
    if count < 3 or item.n_obs < count:
        raise ValueError(f"评估至少需要 3 个细胞，当前数据不能无放回抽取 {count} 个细胞")
    if item.n_obs == count:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(item.n_obs, count, replace=False))


def dense_block(item, rows, columns):
    """支持原始、稀疏及只读 backed H5AD；保留 NaN 和原始数值。"""
    rows = np.arange(item.n_obs)[rows]
    columns = np.arange(item.n_vars)[columns]
    if not len(rows) or not len(columns):
        return np.empty((len(rows), len(columns)), dtype=np.float64)
    if not item.isbacked:
        matrix = item.X[np.ix_(rows, columns)]
        return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=np.float64)
    # HDF5 只使用一个非连续轴；按行分块，避免一次读取全数据。
    result = np.empty((len(rows), len(columns)), dtype=np.float64)
    start, stop = int(columns.min()), int(columns.max()) + 1
    for offset in range(0, len(rows), 32):
        selected = rows[offset:offset + 32]
        matrix = item[selected, start:stop].X
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
        result[offset:offset + len(selected)] = np.asarray(matrix)[:, columns - start]
    return result


def read_labels(item, rows, label_key="Subclass"):
    """只读取保存的真实类型标签；不构建、推断或替换为聚类标签。"""
    if label_key not in item.obs or item.obs[label_key].iloc[rows].isna().any():
        raise ValueError(f"数据缺少完整的真实类型标签 obs[{label_key!r}]")
    labels = item.obs[label_key].iloc[rows].astype(str).to_numpy()
    if np.any(np.char.strip(labels.astype(str)) == ""):
        raise ValueError("真实类型标签不能为空")
    return labels


def natural_reference_statistics(item, rows, natural_count, label_key="Subclass", chunk_size=512):
    """仅在真实参照的原始区间计算中位数和按真实类型分组的 ANOVA。"""
    labels = read_labels(item, rows, label_key)
    levels = np.unique(labels)
    if len(levels) < 2 or len(levels) >= len(rows):
        raise ValueError("ANOVA 需要至少两种真实类型，且细胞数大于类型数")
    fill = np.full(natural_count, np.nan)
    scores = np.full(natural_count, np.nan)
    for start in range(0, natural_count, chunk_size):
        stop = min(start + chunk_size, natural_count)
        values = dense_block(item, rows, slice(start, stop))
        available = np.isfinite(values).any(axis=0)
        values[~np.isfinite(values)] = np.nan
        medians = np.full(stop - start, np.nan)
        medians[available] = np.nanmedian(values[:, available], axis=0)
        fill[start:stop] = medians
        values = values[:, available]
        np.copyto(values, medians[available][None, :], where=~np.isfinite(values))
        grand_mean = values.mean(axis=0)
        between = np.zeros(values.shape[1])
        within = np.zeros(values.shape[1])
        for level in levels:
            group = values[labels == level]
            mean = group.mean(axis=0)
            between += len(group) * (mean - grand_mean) ** 2
            within += ((group - mean) ** 2).sum(axis=0)
        numerator = between / (len(levels) - 1)
        denominator = within / (len(rows) - len(levels))
        local = np.divide(numerator, denominator, out=np.full(values.shape[1], np.nan), where=denominator > 0)
        local[(denominator == 0) & (numerator > 0)] = np.inf
        scores[start:stop][available] = local
    if not np.isfinite(fill).any():
        raise ValueError("真实参照的原始区间没有有效观测")
    fill[~np.isfinite(fill)] = np.median(fill[np.isfinite(fill)])
    return fill, scores


def select_features(scores, count):
    """按 ANOVA 排序，最多选择 count 个有效原始区间，结果保持原始列序。"""
    eligible = np.flatnonzero(np.isfinite(scores) | np.isposinf(scores))
    if count < 2 or eligible.size < 2:
        raise ValueError("至少需要两个可用于 ANOVA 排序的原始区间")
    order = np.argsort(scores[eligible], kind="stable")[-min(count, len(eligible)):]
    return np.sort(eligible[order])


def imputed_features(item, rows, selected, fill):
    """所有数据共享真实参照的逐区间填充值，不截断生成值。"""
    values = dense_block(item, rows, selected)
    np.copyto(values, fill[selected][None, :], where=~np.isfinite(values))
    return values.astype(np.float32)
