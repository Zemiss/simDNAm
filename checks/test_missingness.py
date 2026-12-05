from importlib import import_module

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix


@pytest.mark.parametrize("sparse", [False, True])
def test_missingness_preserves_zero_and_distinguishes_cell_and_window_patterns(tmp_path, sparse):
    module = import_module("evaluate.任务一.benchmark.missingness")
    real = np.array([[np.nan, np.nan, 0], [np.nan, 0, 1], [0, 1, 0.5]])
    synthetic = np.array([[np.nan, 1, 0], [0, np.nan, 0], [np.nan, 0, 1]])
    for name, values in [("真实留出", real), ("方法", synthetic), ("无缺失", np.zeros_like(real))]:
        item = ad.AnnData(csr_matrix(values) if sparse else values,
                          obs=pd.DataFrame({"Subclass": ["a", "a", "b"]}, index=["0", "1", "2"]))
        item.write_h5ad(tmp_path / f"{name}.h5ad")

    summary = module.run_missingness(tmp_path / "真实留出.h5ad",
        {name: tmp_path / f"{name}.h5ad" for name in ("方法", "无缺失")}, tmp_path / "results").set_index("方法")
    assert summary.loc["真实留出", "总体缺失率（%）"] == pytest.approx(100 / 3)
    assert summary.loc["方法", "细胞缺失率 1-WD（百分点）"] == pytest.approx(200 / 9)
    assert summary.loc["方法", "窗口缺失率 MAE（百分点）"] == 0
    assert summary.loc["方法", "窗口缺失率 Spearman"] == pytest.approx(1)
    assert summary.loc["无缺失", "窗口缺失率 MAE（百分点）"] == pytest.approx(100 / 3)
    assert np.isnan(summary.loc["无缺失", "窗口缺失率 Spearman"])
    cells = pd.read_csv(tmp_path / "results/cell_missingness.csv")
    np.testing.assert_array_equal(cells.loc[cells["方法"] == "真实留出", "缺失窗口数"], [2, 1, 0])
