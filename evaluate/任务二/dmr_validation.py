"""用已训练模型和独立留出矩阵执行同口径 DMR 验证。"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from data.evaluation import natural_region_count, read_labels, validate_region_axis
from data.paths import check_output, require_environment
from evaluate.任务二.spike_in import DMR_EFFECTS, DMR_REPEATS, differential_methylation


METHODS = ("真实数据", "simDNAm", "Independent_ZOIB", "PCA_GMM")
WEAK_EFFECT = 0.3
REFERENCE_FDR_TOLERANCE = 0.02
NOMINAL_FDR = 0.05


def evaluate(paths, output):
    if tuple(paths) != METHODS:
        raise ValueError(f"输入方法及顺序须为 {METHODS}")
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        matrices = {}
        for name, path in paths.items():
            item = ad.read_h5ad(path, backed="r")
            stack.callback(item.file.close)
            matrices[name] = item
        heldout = matrices[METHODS[0]]
        natural = natural_region_count(heldout.var_names)
        if not natural:
            raise ValueError("真实留出矩阵不含天然窗口")
        for item in matrices.values():
            validate_region_axis(heldout, item)
        rows = {name: np.arange(item.n_obs) for name, item in matrices.items()}
        labels = {name: read_labels(item, rows[name]) for name, item in matrices.items()}
        quotas = pd.Series(labels[METHODS[0]]).value_counts().sort_index()
        for name, identity in labels.items():
            actual = pd.Series(identity).value_counts().sort_index()
            if not actual.equals(quotas):
                raise ValueError(f"{name} 的亚类配额与真实留出矩阵不一致")
        summary, subclasses = differential_methylation(matrices, rows, labels, natural, output, seed=42)

    weak = summary.loc[summary["效应大小"].eq(WEAK_EFFECT)].copy()
    real_fdr = weak.loc[weak["方法"].eq(METHODS[0]), "实测FDR"].item()
    weak["真实实测FDR"] = real_fdr
    weak["FDR差值"] = weak["实测FDR"] - real_fdr
    weak["达到贴合阈值"] = weak["FDR差值"].abs().le(REFERENCE_FDR_TOLERANCE)
    weak["不超过名义FDR"] = weak["实测FDR"].le(NOMINAL_FDR)
    weak.to_csv(output / "weak_effect_fdr.csv", index=False)

    protocol = {"种子": 42, "方法": list(METHODS), "留出细胞数": int(heldout.n_obs),
                "天然窗口": natural, "亚类细胞数": subclasses, "重复数每亚类": DMR_REPEATS,
                "效应大小": DMR_EFFECTS, "弱效应贴合绝对差阈值": REFERENCE_FDR_TOLERANCE,
                "名义FDR": NOMINAL_FDR,
                "输入": {name: {"文件名": Path(path).name, "字节数": Path(path).stat().st_size}
                         for name, path in paths.items()},
                "评分源码SHA256": hashlib.sha256(Path(differential_methylation.__code__.co_filename).read_bytes()).hexdigest()}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="场景到有序方法路径的 JSON 映射")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_environment()
    output = check_output(args.output)
    scenarios = json.loads(args.inputs.read_text(encoding="utf-8"))
    for scenario, paths in scenarios.items():
        print(f"开始 {scenario}", flush=True)
        evaluate(paths, check_output(output / scenario))


if __name__ == "__main__":
    main()
