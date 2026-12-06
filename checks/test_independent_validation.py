import anndata as ad
import numpy as np
import pandas as pd
import pytest

from data.preprocessing import prepare_dataset
from evaluate.任务一.A2.chromosome_bootstrap import summarize_pair_details
from evaluate.任务一.A2.genomic_distance import DISTANCE_ERROR_COLUMN, autosome_grid, genomic_distance_error


def test_autosome_count_controls_human_windows():
    axis = ['chr19_1_10000', 'chr22_10001_20000', 'chr23_1_10000', 'chrX_1_10000', 'chr22_1_5000']
    grid, chromosomes, positions = autosome_grid(axis, 22)
    assert chromosomes.tolist() == [19, 22, 0, 0, 0]
    assert positions[1] == 1 and grid[22, 1] == 1
    assert autosome_grid(axis, 19)[1].tolist() == [19, 0, 0, 0, 0]


def test_chromosome_bootstrap_keeps_matched_pairs_and_pair_weighted_profiles():
    pairs = []
    for distance in range(6):
        for chromosome, count, offset in ((1, 2, .2), (2, 1, .5)):
            background = .1 if distance == 5 else 0.
            for _ in range(count):
                pairs.append(('Subclass', distance, chromosome, background, background,
                              background + (offset if distance < 5 else 0.)))
    data = pd.DataFrame(pairs, columns=['subclass', 'distance_bin', 'chromosome', '真实留出', 'simDNAm', 'baseline'])
    points, curves, _, contrasts = summarize_pair_details([data], ['simDNAm', 'baseline'], autosomes=2, repeats=3000)
    assert np.isclose(points.set_index('method').at['baseline', 'curve_mae'], .3)
    assert curves['n_pairs'].eq(3).all()
    assert np.isclose(contrasts.at[0, 'lower_2_5pct'], .2)
    assert np.isclose(contrasts.at[0, 'upper_97_5pct'], .5)
    assert contrasts.at[0, 'fraction_simDNAm_lower'] == 1.


def make_data(values, labels, prefix, **metadata):
    obs = pd.DataFrame({"Subclass": labels, **metadata},
                       index=[f"{prefix}_{i}" for i in range(len(values))])
    var = pd.DataFrame(index=[f"chr1_{i * 10000 + 1}_{(i + 1) * 10000}" for i in range(values.shape[1])])
    return ad.AnnData(values, obs=obs, var=var)


def test_prepare_holds_sample_across_sources_and_filters_only_from_training(tmp_path):
    raw = []
    for source, extra_label in [("first", "rare"), ("second", "a")]:
        folder = tmp_path / source
        folder.mkdir()
        path = folder / "raw.h5ad"
        values = np.tile([0., np.nan, 1.], (16, 1))
        make_data(values, ["a"] * 12 + ["a"] * 3 + [extra_label], source,
                  Sample=["train"] * 12 + ["test"] * 4).write_h5ad(path)
        raw.append(path)

    output = tmp_path / "split"
    report = prepare_dataset(raw, output, holdout_key="Sample", holdout_groups=["test"])
    train, test = (ad.read_h5ad(output / f"{name}Real.h5ad") for name in ("Training", "Heldout"))
    assert set(train.obs["holdout_group"]) == {"train"}
    assert set(test.obs["holdout_group"]) == {"test"}
    assert set(test.obs["source_dataset"]) == {"first", "second"}
    assert set(test.obs["Subclass"]) == {"a"}
    assert (train.n_obs, test.n_obs) == (24, 7)
    assert report["留出组"] == ["test"]
    assert report["留出过滤细胞数"] == 1


def test_a2_can_reserve_train_only_controls_in_cross_source_holdout():
    rng = np.random.default_rng(42)
    reference = rng.random((142, 1200))
    test = rng.random((102, 1200))
    datasets = {
        "训练参照": make_data(reference, ["a"] * len(reference), "train", source_dataset="source_a"),
        "真实数据": make_data(test, ["a"] * len(test), "test", source_dataset="source_b"),
        "合成": make_data(test, ["a"] * len(test), "synthetic"),
    }
    rows = {name: np.arange(data.n_obs) for name, data in datasets.items()}
    default, _ = genomic_distance_error(datasets, rows, ["合成"], 1200, seed=42)
    across, protocol = genomic_distance_error(datasets, rows, ["合成"], 1200, seed=42, match_source=False)
    assert default[DISTANCE_ERROR_COLUMN].isna().all()
    assert across[DISTANCE_ERROR_COLUMN].iloc[0] == pytest.approx(0.)
    assert protocol["有效亚类"] == {"a": 102}
    assert protocol["参照来源配额"] == {"a": {"source_a": 102}}


def test_transfer_matches_training_counts_and_predicts_only_real_holdout(tmp_path):
    from evaluate.任务二.transfer import evaluate

    rng = np.random.default_rng(42)
    full_labels = np.array(["a"] * 16 + ["b"] * 16)
    test_labels = np.array(["a"] * 7 + ["b"] * 6)
    synth_labels = np.array(["a"] * 4 + ["b"] * 9)
    create = lambda labels, prefix: make_data(
        (labels == "b")[:, None] * 0.8 + rng.random((len(labels), 12)) * 0.1, labels, prefix)
    datasets = {
        "训练参照": create(full_labels, "train"),
        "真实数据": create(test_labels, "test"),
        "合成": create(synth_labels, "sim"),
    }
    rows = {name: np.arange(data.n_obs) for name, data in datasets.items()}
    summary, protocol = evaluate(datasets, rows, ["合成"], 12, tmp_path, {"seed": 42})
    assert protocol["配对训练配额"] == {"a": 4, "b": 9}
    assert set(summary["方法"]) == {"真实训练等量抽样", "合成"}
    assert summary["宏平均F1"].eq(1).all()
    predictions = pd.read_csv(tmp_path / "真实留出预测.csv")
    assert set(predictions["细胞ID"]) == set(datasets["真实数据"].obs_names)
    assert len(predictions) == 2 * 3 * len(test_labels)
    sample = pd.read_csv(tmp_path / "分类器训练细胞.csv")
    assert sample.groupby(["方法", "种子", "Subclass"]).size().unstack().eq({"a": 4, "b": 9}).all().all()
