"""在项目根目录或任意位置，核对新实验与归档全窗口结果；不读取原始矩阵。"""

import argparse, sys
from pathlib import Path
import pandas as pd, numpy as np, json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.paths import PROJECT, matrix_path


def validate(root, archive):
    prior = pd.read_csv(archive)
    data = pd.read_csv(root / "endpoint.csv")
    detail = pd.read_csv(root / "subclass.csv")
    methods = ["Independent ZOIB", "ZOIB + simDNAm mask", "simDNAm"]
    assert len(data) == 15 and len(data.split.unique()) == 5
    prior = prior.rename(
        columns={
            "场景": "split",
            "方法": "method",
            "A1 加权1-WD": "archive_W1",
            "端点比例误差（百分点）": "archive_endpoint_pp",
        }
    )
    prior["method"] = prior.method.replace({"条件Gaussian": "simDNAm"})
    compare = data.merge(
        prior[["split", "method", "archive_W1", "archive_endpoint_pp"]],
        how="inner",
        on=["split", "method"],
        validate="one_to_one",
    )
    assert len(compare) == 10
    compare["delta_W1"] = compare.observed_W1_native - compare.archive_W1
    compare["delta_endpoint_pp"] = compare.endpoint_abs_pp - compare.archive_endpoint_pp
    assert (compare.delta_W1.abs() < 2.0e-10).all() and (
        compare.delta_endpoint_pp.abs() < 2.0e-10
    ).all()
    for split, g in data.groupby("split"):
        match = g.set_index("method").loc[methods]
        assert match.observed.iloc[1] == match.observed.iloc[2]
        assert match.common_subclass_windows.nunique() == 1
        audit = json.loads((root / f"{split}_verified.json").read_text(encoding="utf-8"))
        assert all(
            audit[c] for c in ("same_axis", "same_subclass_row_order", "exact_mask_equality_B_C")
        )
        for m, r in match.iterrows():
            tmp = detail.loc[(detail.split == split) & (detail.method == m)]
            assert (
                len(tmp) == r.n_subclasses and tmp.common_windows.sum() == r.common_subclass_windows
            )
            assert abs(tmp.weight.sum() - 1) < 1e-10 and tmp.observed.sum() == r.observed
            for k in ["observed_W1_common", "observed_W1_native", "window_endpoints_abs_pp"]:
                assert np.isclose(r[k], np.average(tmp[k], weights=tmp.weight), atol=1e-12, rtol=0)
            for i, v in enumerate(["zero", "one"]):
                assert (
                    abs(
                        r[f"exact{i}_signed_pp"]
                        - (r[v] / r.observed - r["heldout_" + v] / r.heldout_observed) * 100
                    )
                    < 1e-10
                )
    print(
        "已核验 15 行结果和",
        len(detail),
        "行亚类记录，与归档的最大误差分别为",
        compare.delta_W1.abs().max(),
        compare.delta_endpoint_pp.abs().max(),
    )
    print(
        data[
            [
                "split",
                "method",
                "exact0_signed_pp",
                "exact1_signed_pp",
                "endpoint_abs_pp",
                "window_endpoints_abs_pp",
                "observed_W1_common",
                "observed_W1_native",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument(
        "--archive",
        type=Path,
        default=PROJECT / "outputs/reports/simdnam_gaussian_benchmark/全窗口保真性.csv",
    )
    a = p.parse_args()
    validate(matrix_path(a.root), a.archive)
