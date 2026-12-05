"""边缘分布、亚类均值及端点比例指标。"""
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import pearsonr
from data.evaluation import dense_block, read_labels


ENDPOINT_ERROR_COLUMN = "端点比例误差"


def endpoint_counts(values, finite_count):
    return np.array([np.count_nonzero(values == 0), np.count_nonzero(values == 1), finite_count],
                    dtype=np.int64)


def count_endpoints(item, rows, natural_count, chunk_size=512):
    """对评估细胞的自然区域分块累计精确 0、精确 1 和有限观测数。"""
    counts = np.zeros(3, dtype=np.int64)
    for start in range(0, natural_count, chunk_size):
        values = dense_block(item, rows, slice(start, min(start + chunk_size, natural_count)))
        counts += endpoint_counts(values, np.count_nonzero(np.isfinite(values)))
    return counts


def endpoint_inflation_error(reference_counts, candidate_counts):
    """精确 0 和 1 占比的绝对差之和，单位为百分点。"""
    reference_total, candidate_total = reference_counts[2], candidate_counts[2]
    if reference_total == 0 or candidate_total == 0:
        return np.nan
    differences = reference_counts[:2] / reference_total - candidate_counts[:2] / candidate_total
    return float(100 * np.abs(differences).sum())


@njit(cache=True)
def integrate_cdf_difference(left, right, reference_counts, candidate_counts):
    distances = np.full(len(reference_counts), np.nan)
    for column in range(len(distances)):
        n_left, n_right = reference_counts[column], candidate_counts[column]
        if n_left == 0 or n_right == 0:
            continue
        i = j = 0
        previous = min(left[column, 0], right[column, 0])
        area = 0.0
        while i < n_left or j < n_right:
            take_left = j == n_right or (i < n_left and left[column, i] <= right[column, j])
            value = left[column, i] if take_left else right[column, j]
            area += (value - previous) * abs(i * n_right - j * n_left)
            previous = value
            if take_left:
                i += 1
            else:
                j += 1
        distances[column] = area / (n_left * n_right)
    return distances


def column_wasserstein_1(reference, candidate):
    """用排序后的两批有限观测积分经验 CDF 差，逐区域计算精确 1-WD。"""
    finite_left, finite_right = np.isfinite(reference.T), np.isfinite(candidate.T)
    left = np.sort(np.where(finite_left, reference.T, np.inf), axis=1)
    right = np.sort(np.where(finite_right, candidate.T, np.inf), axis=1)
    return integrate_cdf_difference(left, right, finite_left.sum(axis=1), finite_right.sum(axis=1))


def finite_means(values, axis):
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    return np.divide(np.where(finite, values, 0).sum(axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def a1_metrics(reference, candidate, reference_rows, candidate_rows, natural_count,
               label_key="Subclass", chunk_size=512, *, distance_only=False):
    """计算按真实类型比例加权的边缘指标及合并观测的端点比例误差。"""
    labels = [read_labels(item, rows, label_key) for item, rows in
              [(reference, reference_rows), (candidate, candidate_rows)]]
    levels, counts = np.unique(labels[0], return_counts=True)
    state = {level: {"distances": [], "means": [[], []]} for level in levels}
    cell_sums = [np.zeros(len(reference_rows)), np.zeros(len(candidate_rows))]
    cell_counts = [np.zeros(len(reference_rows)), np.zeros(len(candidate_rows))]
    endpoint_totals = np.zeros((2, 3), dtype=np.int64)
    for start in range(0, natural_count, chunk_size):
        columns = slice(start, min(start + chunk_size, natural_count))
        blocks = [dense_block(reference, reference_rows, columns), dense_block(candidate, candidate_rows, columns)]
        if not distance_only:
            for index, block in enumerate(blocks):
                finite = np.isfinite(block)
                cell_sums[index] += np.where(finite, block, 0).sum(axis=1)
                block_counts = finite.sum(axis=1)
                cell_counts[index] += block_counts
                endpoint_totals[index] += endpoint_counts(block, block_counts.sum())
        for level in levels:
            groups = [block[label == level] for block, label in zip(blocks, labels)]
            distances = column_wasserstein_1(*groups)
            state[level]["distances"].append(distances[np.isfinite(distances)])
            if not distance_only:
                for index, group in enumerate(groups):
                    state[level]["means"][index].append(finite_means(group, axis=0))
    if distance_only:
        distances = [np.concatenate(state[level]["distances"]) for level in levels]
        values = np.array([items.mean() if items.size else np.nan for items in distances])
        return {"加权 1-WD": float(np.sum((counts / len(reference_rows)) * values))}, None
    cell_means = [np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
                  for total, count in zip(cell_sums, cell_counts)]
    details = []
    for level, count in zip(levels, counts):
        item = state[level]
        distances = np.concatenate(item["distances"])
        means = [np.concatenate(parts) for parts in item["means"]]
        common = np.isfinite(means[0]) & np.isfinite(means[1])
        x, y = means[0][common], means[1][common]
        pearson = float(pearsonr(x, y).statistic) if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
        type_means = []
        for values, label in zip(cell_means, labels):
            values = values[(label == level) & np.isfinite(values)]
            type_means.append(values.mean() if len(values) else np.nan)
        details.append({"细胞类型": level, "真实类型权重": count / len(reference_rows),
                        "真实细胞数": int(count), "合成细胞数": int((labels[1] == level).sum()),
                        "1-WD": distances.mean() if distances.size else np.nan,
                        "MSE": (type_means[1] - type_means[0]) ** 2, "Pearson": pearson,
                        "有效区域数": int(distances.size), "真实类型均值": type_means[0],
                        "合成类型均值": type_means[1]})
    details = pd.DataFrame(details)
    weights = details["真实类型权重"].to_numpy()
    summary = {}
    for column in ["1-WD", "MSE", "Pearson"]:
        values = details[column].to_numpy()
        summary["加权 " + column] = float(np.sum(weights * values)) if np.isfinite(values).all() else np.nan
    valid = np.isfinite(details[["1-WD", "MSE", "Pearson"]]).all(axis=1)
    summary["有效细胞类型权重"] = float(weights[valid].sum())
    summary[ENDPOINT_ERROR_COLUMN] = endpoint_inflation_error(*endpoint_totals)
    return summary, details
