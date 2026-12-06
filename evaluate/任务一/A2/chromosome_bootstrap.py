"""按整条常染色体配对重抽样，保留方法间共同区域对。"""
import numpy as np
import pandas as pd


def summarize_pair_details(details, methods, *, autosomes, reference="真实留出", seed=42, repeats=3000):
    pairs = pd.concat(details, ignore_index=True)
    groups = ["subclass", "distance_bin", "chromosome"]
    labels = list(pairs["subclass"].unique())
    columns = [reference, *methods]
    index = pd.MultiIndex.from_product([labels, range(6), range(1, autosomes + 1)], names=groups)
    summed = pairs.groupby(groups)[columns].sum().reindex(index, fill_value=0)
    counts = pairs.groupby(groups).size().reindex(index, fill_value=0)
    values = summed.to_numpy().reshape(len(labels), 6, autosomes, len(columns))
    totals = counts.to_numpy().reshape(len(labels), 6, autosomes)
    profiles = values.sum(axis=2) / totals.sum(axis=2)[..., None]
    corrected = profiles[:, :-1] - profiles[:, -1:]
    errors = abs(corrected - corrected[..., :1]).mean(axis=1)
    weights = np.random.default_rng(seed).multinomial(autosomes, np.full(autosomes, 1 / autosomes), size=repeats)
    denominators = np.einsum("rb,adb->rad", weights, totals)
    valid = (denominators > 0).all(axis=(1, 2))
    if not valid.all():
        raise ValueError("染色体重抽样出现无有效区域对的距离层")
    boot = np.einsum("rb,adbm->radm", weights, values) / denominators[..., None]
    boot = boot[:, :, :-1] - boot[:, :, -1:]
    boot_errors = abs(boot - boot[..., :1]).mean(axis=(1, 2))
    point = pd.Series(errors.mean(axis=0), index=columns, name="curve_mae")
    simdnam_index = columns.index("simDNAm")
    contrasts = []
    for j, method in enumerate(columns):
        if method in (reference, "simDNAm"):
            continue
        delta = boot_errors[:, j] - boot_errors[:, simdnam_index]
        lower, upper = np.percentile(delta, [2.5, 97.5])
        contrasts.append((method, point[method] - point["simDNAm"], lower, upper, (delta > 0).mean()))
    bootstrap = pd.DataFrame(contrasts, columns=["comparison", "observed_mae_difference_vs_simDNAm",
                                                "lower_2_5pct", "upper_97_5pct", "fraction_simDNAm_lower"])
    display = []
    for i, name in enumerate(labels):
        for j, method in enumerate(columns):
            for distance_bin, count in enumerate(totals[i].sum(axis=1)):
                mean = profiles[i, distance_bin, j]
                display.append((name, method, distance_bin, mean, mean - profiles[i, -1, j], count))
    profiles = pd.DataFrame(display, columns=["subclass", "method", "distance_bin", "mean_r", "excess_r", "n_pairs"])
    subclass = pd.DataFrame(errors, index=pd.Index(labels, name="subclass"), columns=columns)
    return point.rename_axis("method").reset_index(), profiles, subclass, bootstrap
