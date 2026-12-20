import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

from data.baseline import prepare_imputed_training
from data import paths
from data.preprocessing import prepare_dataset
from data.training import fit_selection_reference, load_target_labels, load_training_input
from evaluate.runtime import run_evaluation


def test_preparation_and_training_keep_natural_axis(tmp_path):
    regions = pd.DataFrame(index=[f"natural_{i}" for i in range(12)])
    obs = pd.DataFrame({"Subclass": ["a"] * 10 + ["b"] * 10}, index=[f"raw_{i}" for i in range(20)])
    raw = tmp_path / "raw.h5ad"
    ad.AnnData(np.random.default_rng(7).random((20, len(regions))), obs=obs, var=regions).write_h5ad(raw)
    output = tmp_path / "prepared"
    report = prepare_dataset([raw], output)
    train, target = (output / f"{name}Real.h5ad" for name in ("Training", "Heldout"))
    assert report["天然区域数"] == len(regions)
    for path in (train, target):
        assert ad.read_h5ad(path).var_names.equals(regions.index)
    loaded = load_training_input(train, tmp_path / "cache")
    try:
        assert loaded["matrix"].shape[1] == len(regions)
        assert len(load_target_labels(target, loaded["feature_names"], ["a", "b"])) == 4
    finally:
        loaded["matrix"]._mmap.close()
    imputed, _, _ = prepare_imputed_training(train, target, tmp_path / "imputed")
    assert ad.read_h5ad(imputed).var_names.equals(regions.index)


def test_training_rejects_old_expanded_input(tmp_path):
    regions = ["region_0", "region_1", "region_0__duplicate_0000"]
    obs = pd.DataFrame({"Subclass": ["a"] * 12}, index=[f"cell_{i}" for i in range(12)])
    path = tmp_path / "expanded.h5ad"
    ad.AnnData(np.ones((12, 3)), obs=obs, var=pd.DataFrame(index=regions)).write_h5ad(path)
    with pytest.raises(ValueError, match="天然区域"):
        load_training_input(path, tmp_path / "cache")


def test_selection_reference_fits_only_training_rows():
    x = np.random.default_rng(42).random((10, 6))
    labels = np.repeat(["a", "b"], 5)
    fit, val = [0, 1, 2, 3, 5, 6, 7, 8], [4, 9]
    before = fit_selection_reference(x, fit, val, labels, 6, top_regions=4)
    x[val] = 0
    after = fit_selection_reference(x, fit, val, labels, 6, top_regions=4)
    np.testing.assert_array_equal(before["selected"], after["selected"])
    np.testing.assert_array_equal(before["fill"], after["fill"])
    np.testing.assert_allclose(before["pca"].components_, after["pca"].components_)
    with pytest.raises(ValueError, match="重叠"):
        fit_selection_reference(x, fit, [0], labels, 6)


def test_matrix_paths_use_the_output_root_and_keep_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path / "results")
    assert paths.matrix_path("outputs/data/real.h5ad") == tmp_path / "results/data/real.h5ad"
    assert paths.matrix_path(tmp_path / "real.h5ad") == tmp_path / "real.h5ad"


def test_evaluation_rejects_non_natural_axis(tmp_path):
    natural = [f"region_{i}" for i in range(10)]
    method_axis = natural + ["region_0__duplicate_0000", "region_1__duplicate_0001"]
    for name, axis in [("reference", natural), ("heldout", natural), ("method", method_axis)]:
        obs = pd.DataFrame({"Subclass": ["a"] * 4}, index=[f"{name}_{i}" for i in range(4)])
        ad.AnnData(np.ones((4, len(axis))), obs=obs, var=pd.DataFrame(index=axis)).write_h5ad(tmp_path / f"{name}.h5ad")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"reference_h5ad": "reference.h5ad", "real_h5ad": "heldout.h5ad",
                                      "synthetic_h5ad": {"method": "method.h5ad"}, "output_dir": "outputs"}))

    def evaluate(datasets, rows, methods, natural_count, output, config, region_path):
        pytest.fail("应该在调用指标前发现非天然区域轴")

    with pytest.raises(ValueError, match="天然区域轴"):
        run_evaluation(config, "A2", evaluate)
