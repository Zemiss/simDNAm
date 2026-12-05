from importlib import import_module
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance


def load_evaluation(name, filename="evaluate"):
    return import_module(f"evaluate.{name}.{filename}")


def test_benchmark_reports_endpoint_error_in_both_modes(tmp_path, monkeypatch):
    benchmark = load_evaluation("任务一.benchmark")
    rng = np.random.default_rng(3)
    datasets = {}
    for name in ("训练参照", "真实数据", "Fixture"):
        values = rng.uniform(size=(30, 11))
        values[1:4, 0] = np.nan
        if name == "真实数据":
            values[0, :4] = [0, 0, 1, 0.999]
        elif name == "Fixture":
            values[0, :4] = [0, 1, 1, 0.999]
            values[4, 0] = np.inf
            values[:, 8:] = 1 - values[:, :3]
            values[5, 8:] = 1
        if name != "Fixture":
            values[:, 8:] = values[:, :3]
        datasets[name] = ad.AnnData(values, obs=pd.DataFrame(
            {"Subclass": ["a"] * 15 + ["b"] * 15}, index=[f"{name}{i}" for i in range(30)]
        ), var=pd.DataFrame(index=[f"chr1:{i}-{i + 1}" for i in range(11)]))
    rows = {name: np.arange(30) for name in datasets}
    config = dict(a3_top_regions=5, spearman_top_regions=5, pca_components=3, seed=42,
                  milisi_neighbors=7, umap_seed=42, genome_assembly="mm10")
    endpoint_column = "端点比例误差"
    distance_column = "距离分层共甲基化误差"
    quick_dir = tmp_path / "quick"
    quick_dir.mkdir()
    with monkeypatch.context() as patch:
        def unexpected_wasserstein(*args):
            pytest.fail("快速模式调用了 1-WD")

        patch.setattr("evaluate.任务一.A1.metrics.column_wasserstein_1", unexpected_wasserstein)
        def unexpected_full_a2(*args, **kwargs):
            pytest.fail("快速模式调用了完整 A2")

        patch.setattr(benchmark, "evaluate_a2", unexpected_full_a2)
        quick, protocol = benchmark.evaluate(datasets, rows, ["Fixture"], 8, quick_dir, config, quick=True)
    assert quick.columns.tolist() == ["方法", endpoint_column, distance_column, "细胞混合度（miLISI）"]
    assert protocol["距离分层共甲基化"]["有效亚类"] == {}
    assert np.isnan(quick.loc[0, distance_column])
    assert sorted(path.name for path in quick_dir.iterdir()) == ["summary.csv"]

    # 真实有 237 个有限观测，合成有 236 个。端点比例分别朝相反方向变化。
    expected = 100 * (abs(2 / 237 - 1 / 236) + abs(1 / 237 - 2 / 236))
    np.testing.assert_allclose(quick.loc[0, endpoint_column], expected)
    regions = tmp_path / "regions.csv"
    pd.DataFrame({"原region": datasets["真实数据"].var_names[:1], "展示名称": ["Window"], "基因组版本": ["mm10"],
                  "文献来源": ["Fixture"], "单区域展示": [1], "展示细胞类型": ["a|b"]}).to_csv(regions, index=False)
    monkeypatch.setattr("umap.UMAP.fit_transform", lambda self, x: x[:, :2])
    full_dir = tmp_path / "full"
    full, _ = benchmark.evaluate(datasets, rows, ["Fixture"], 8, full_dir, config, regions)
    assert full.columns.tolist() == ["方法", "边缘分布距离（1-WD）", "亚类均值误差（MSE）", "区域均值相关（Pearson）", endpoint_column,
                                     distance_column, "细胞混合度（miLISI）"]
    assert {path.stem for path in full_dir.rglob("*.png")} == {"marginal_distribution", "joint_umap"}
    shared = ["方法", endpoint_column, distance_column, "细胞混合度（miLISI）"]
    pd.testing.assert_frame_equal(quick[shared], full[shared])
    a1 = pd.read_csv(full_dir / "marginal" / "marginal_summary.csv")
    np.testing.assert_allclose(a1.loc[0, "端点比例误差"], expected)
    a2 = pd.read_csv(full_dir / "comethylation" / "comethylation_summary.csv")
    assert a2.loc[0, "方法"] == "Fixture" and np.isnan(a2.loc[0, distance_column])


def test_rbf_mmd_detects_joint_structure_with_identical_marginals():
    from evaluate.任务一.A2.metrics import rbf_mmd

    real = np.tile([[0., 0.], [1., 1.]], (8, 1))
    changed = np.tile([[0., 1.], [1., 0.]], (8, 1))
    np.testing.assert_array_equal(np.sort(real, axis=0), np.sort(changed, axis=0))
    np.testing.assert_allclose(rbf_mmd(real, real[::-1], 1.), 0., atol=1e-12)
    assert rbf_mmd(real, changed, 1.) > 0.3


def test_quick_a2_detects_natural_local_dependence_and_excludes_copies(tmp_path):
    benchmark = load_evaluation("任务一.benchmark")
    rng = np.random.default_rng(42)
    natural_count = 1200
    training = rng.random((220, natural_count))
    heldout = rng.random((112, natural_count))
    heldout[:, 1::2] = heldout[:, ::2]
    shuffled = np.column_stack([rng.permutation(column) for column in heldout.T])
    training = np.column_stack([training, training[:, :3]])
    heldout = np.column_stack([heldout, heldout[:, :3]])
    shuffled = np.column_stack([shuffled, shuffled[:, :3]])
    changed_copies = heldout.copy()
    changed_copies[:, natural_count:] = 1 - changed_copies[:, natural_count:]
    regions = pd.DataFrame(index=[f"chr1_{i * 10000 + 1}_{(i + 1) * 10000}" for i in range(natural_count)]
                           + [f"复制{i}" for i in range(3)])
    datasets = {
        name: ad.AnnData(values, obs=pd.DataFrame(
            {"Subclass": ["a"] * (200 if name == "训练参照" else 100)
             + ["b"] * (20 if name == "训练参照" else 12), "source_dataset": "fixture"},
            index=[f"{name}{i}" for i in range(len(values))],
        ), var=regions)
        for name, values in [("训练参照", training), ("真实数据", heldout),
                             ("正常复制", heldout), ("反向复制", changed_copies), ("打乱天然区", shuffled)]
    }
    rows = {name: np.arange(item.n_obs) for name, item in datasets.items()}
    config = dict(a3_top_regions=8, pca_components=3, milisi_neighbors=5, seed=42)
    summary, protocol = benchmark.evaluate(datasets, rows, ["正常复制", "反向复制", "打乱天然区"],
                                           natural_count, tmp_path, config, quick=True)
    assert protocol["细胞混合度"]["PCA维数"] == 3
    assert protocol["距离分层共甲基化"]["有效亚类"] == {"a": 100}
    scores = summary["距离分层共甲基化误差"]
    np.testing.assert_allclose(scores.iloc[:2], 0, atol=1e-12)
    assert scores.iloc[2] > 0.05
    np.testing.assert_allclose(summary["细胞混合度（miLISI）"].iloc[:2], summary.loc[0, "细胞混合度（miLISI）"])
    output = tmp_path / "standalone_a2"
    output.mkdir()
    standalone, _ = load_evaluation("任务一.A2").evaluate(datasets, rows, ["正常复制", "反向复制", "打乱天然区"],
                                                     natural_count, output, {**config, "spearman_top_regions": 5})
    pd.testing.assert_frame_equal(standalone, summary[["方法", "距离分层共甲基化误差"]])
    assert (output / "distance_profiles.csv").is_file()
    assert not list(output.rglob("*.png"))


def test_umap_interleaves_every_cell_with_equal_scales(tmp_path, monkeypatch):
    from matplotlib.colors import to_rgba
    from evaluate.任务一.A3 import plotting

    coordinates = pd.DataFrame({"方法": "Fixture", "来源": ["真实"] * 6 + ["合成"] * 6,
                                "UMAP1": np.arange(12), "UMAP2": np.arange(12) ** 2})
    summary = pd.DataFrame({"方法": ["Fixture"], "miLISI": [1.5]})
    monkeypatch.setattr(plotting, "save_figure", lambda *args: None)
    plotting.plot_joint_umap(coordinates, summary, ["Fixture"], tmp_path)
    figure = plotting.plt.gcf()
    try:
        axis, = figure.axes
        scatter, = axis.collections
        ordered = coordinates.iloc[np.random.default_rng(42).permutation(len(coordinates))]
        np.testing.assert_array_equal(scatter.get_offsets(), ordered[["UMAP1", "UMAP2"]])
        colors = ordered["来源"].map({"真实": "#2F69A1", "合成": "#D97426"})
        np.testing.assert_allclose(scatter.get_facecolors(), [to_rgba(c, .51) for c in colors])
        assert scatter.get_sizes().tolist() == [.48] and len(scatter.get_edgecolors()) == 0
        assert axis.get_aspect() == 1 and len(figure.legends) == 1
    finally:
        plotting.plt.close(figure)


def test_region_wasserstein_keeps_unequal_coverage_and_native_values():
    from evaluate.任务一.A1.metrics import column_wasserstein_1

    real = np.array([[0, 0, np.nan], [1, 1, np.inf], [1, np.nan, np.nan]])
    candidate = np.array([[0, 2, 0], [1, 2, 1], [1, 4, np.nan], [5, np.nan, 1]])
    expected = [wasserstein_distance(real[np.isfinite(real[:, col]), col],
                                     candidate[np.isfinite(candidate[:, col]), col]) for col in (0, 1)]
    np.testing.assert_allclose(column_wasserstein_1(real, candidate), [*expected, np.nan])


def test_downstream_spike_scores_use_known_truth_and_direction():
    from evaluate.任务二.spike_in import score_spikes

    p = np.array([1e-6, 1e-6, 0.8, 1e-6])
    estimates = np.array([0.8, -0.8, -0.2, 0.5])
    result = score_spikes(p, estimates, np.array([1, 1, -1, 0]))
    assert result["有方向召回率"] == pytest.approx(1 / 3)
    assert result["实测FDR"] == pytest.approx(1 / 3)
    null = score_spikes(np.ones(4), estimates, np.zeros(4))
    assert np.isnan(null["有方向召回率"]) and null["实测FDR"] == 0


def test_downstream_joint_table_includes_real_for_all_three_tasks(tmp_path):
    downstream = load_evaluation("任务二")
    rng = np.random.default_rng(12)
    labels = np.repeat(["a", "b"], 46)
    regions = pd.DataFrame(index=[f"chr1_{i * 10000 + 1}_{(i + 1) * 10000}" for i in range(60)])
    datasets = {}
    for name in ("训练参照", "真实数据", "Fixture"):
        values = rng.normal(np.where(labels[:, None] == "a", 0.25, 0.75), 0.05, (len(labels), len(regions)))
        values[:44, 0] = np.nan
        obs = pd.DataFrame({"Subclass": labels, "source_dataset": np.tile(["x", "y"], 46)},
                           index=[f"{name}_{i}" for i in range(len(labels))])
        datasets[name] = ad.AnnData(values, obs=obs, var=regions)
    rows = {name: np.arange(item.n_obs) for name, item in datasets.items()}
    (tmp_path / "figures").mkdir()
    summary, details = downstream.evaluate(datasets, rows, ["Fixture"], len(regions), tmp_path,
                                            {"seed": 42})
    assert {path.stem for path in (tmp_path / "figures").iterdir()} == {"downstream_scores"}
    assert list(summary.columns) == ["方法", "ARI", "有方向召回率", "实测FDR", "宏平均F1"]
    assert list(summary["方法"]) == ["真实数据", "Fixture"]
    assert details["聚类"]["PCA维数"] == 50 and details["聚类"]["近邻数"] == 30
    assert summary["宏平均F1"].eq(1).all()
    dmr = pd.read_csv(tmp_path / "dmr_summary.csv")
    assert set(dmr["方法"]) == {"真实数据", "Fixture"}
    assert dmr.loc[dmr["效应大小"] == 0, "有方向召回率"].isna().all()
    assert dmr.loc[dmr["效应大小"] == 1, "有方向召回率"].min() > 0
    truth = pd.read_csv(tmp_path / "dmr_truth.csv")
    assert regions.index[0] not in set(truth["区域"])
    assert set(truth["方向"]) == {-1, 1}


def test_downstream_figure_keeps_effects_with_identical_pooled_recall():
    from evaluate.任务二.plotting import downstream_figure, plt

    names = ["真实数据", "Fixture"]
    summary = pd.DataFrame({"方法": names, "ARI": [.5, -.12], "宏平均F1": [.9, .8]})
    # 两种方法的三档均值相同，逐档召回率和相对真实留出的差值各不相同。
    dmr = pd.DataFrame({"方法": np.repeat(names, 4), "效应大小": [0, .3, .6, 1.] * 2,
                        "有方向召回率": [np.nan, .1, .6, .8, np.nan, .05, .5, .95]})
    fig = downstream_figure(summary, dmr.sample(frac=1, random_state=42))
    try:
        assert len(fig.axes) == 5
        assert fig.axes[0].get_xlim()[0] < -.12
        panels = fig.axes[2:]
        for axis, delta, rate in zip(panels, [-5, -10, 15], ["5.00%", "50.00%", "95.00%"]):
            np.testing.assert_allclose([line.get_xdata()[0] for line in axis.lines[1:]], [0, delta])
            assert rate in [text.get_text() for text in axis.texts]
            assert axis.get_xlim() == panels[0].get_xlim()
    finally:
        plt.close(fig)


def test_efficiency_sampling_is_nested_and_keeps_all_types():
    efficiency = load_evaluation("任务三")
    labels = np.array(["a"] * 14 + ["b"] * 6 + ["rare"] * 2)
    first = efficiency.stratified_rows(labels, 10, 42)
    second = efficiency.stratified_rows(labels, 15, 42)
    assert len(first) == 10 and len(second) == 15
    assert set(first) <= set(second)
    assert set(labels[first]) == set(labels)


@pytest.mark.parametrize('method', ['Independent_ZOIB', 'PCA_GMM', 'Standard_VAE', 'Standard_Latent_Diffusion'])
def test_efficiency_runs_notebook_baselines(tmp_path, method):
    worker = load_evaluation("任务三", "worker")
    var = pd.DataFrame(index=[f'bin{i}' for i in range(20)])
    values = np.random.default_rng(42).uniform(size=(12, len(var))).astype('float32')
    for filename, labels in [('TrainingReal.h5ad', ['x'] * 6 + ['y'] * 6),
                             ('HeldoutReal.h5ad', ['y', 'x', 'y'])]:
        obs = pd.DataFrame({'Subclass': labels}, index=[f'{filename}_{i}' for i in range(len(labels))])
        ad.AnnData(values[:len(labels)], obs=obs, var=var).write_h5ad(tmp_path / filename)
    args = SimpleNamespace(method=method, inputs=tmp_path, output=tmp_path / 'out',
                           seed=42, device='cpu', epoch_budget=1, threads=1)
    result = ad.read_h5ad(worker.run(args))
    assert result.var_names.equals(var.index)
    assert result.obs['Subclass'].tolist() == ['y', 'x', 'y']
    assert np.isfinite(result.X).all()
