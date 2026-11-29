"""A2 天然区域关联与快速模式的 RBF-MMD。"""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata

RBF_MMD_COLUMN = "RBF-MMD"


def rbf_bandwidth_squared(training_rep, seed):
    """用真实训练 PCA 坐标之间非零平方距离的中位数估计带宽平方。"""
    if len(training_rep) > 1024:
        selected = np.random.default_rng(seed).choice(len(training_rep), 1024, replace=False)
        training_rep = training_rep[selected]
    squared = pdist(training_rep, metric="sqeuclidean")
    positive = squared[squared > 0]
    return float(np.median(positive)) if positive.size else 1.0


def rbf_mmd(reference_rep, candidate_rep, bandwidth_squared):
    """经验核均值的距离，含对角项，返回 MMD。"""
    if not len(reference_rep) or not len(candidate_rep) or not np.isfinite(bandwidth_squared) or bandwidth_squared <= 0:
        raise ValueError("RBF-MMD 需要非空细胞数据和正的有限带宽平方")

    def kernel_mean(x, y):
        total = 0.0
        for start in range(0, len(x), 512):
            squared = cdist(x[start:start + 512], y, metric="sqeuclidean")
            total += np.exp(-squared / (2 * bandwidth_squared)).sum()
        return total / (len(x) * len(y))

    squared = (kernel_mean(reference_rep, reference_rep) + kernel_mean(candidate_rep, candidate_rep)
               - 2 * kernel_mean(reference_rep, candidate_rep))
    return float(np.sqrt(max(0.0, squared)))


def spearman_vector(values):
    ranks = rankdata(values, axis=0, method="average")
    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = np.corrcoef(ranks, rowvar=False)
    return correlations[np.triu_indices(values.shape[1], k=1)]
