"""在不重叠的基因组块间比较细胞缺失率与观测甲基化的关联。"""

from __future__ import annotations
import argparse, hashlib, json, platform, re, sys, time
from collections import Counter
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.paths import OUTPUTS, PROJECT, check_output, matrix_path

S = ["mean", "zero", "one"]
STAGES = ["Liu2023-cell", "Liu2023-10C_190411", "Liu2023-12B_190314", "Liu2021", "Tian2023"]
PROTOCOL = dict(
    assignment="Autosomes and all named windows. For a chrom_start1_end window, SHA256 of UTF-8 chrom:floor((start1-1)/1000000). First byte even=A, odd=B.",
    association="Within subclass, Spearman rho(missing fraction on A, cell observed summary on B); also reverse. No imputation; >=3 finite paired cells, both statistics variable. n>=10 sensitivity.",
    quartiles="Within subclass, training observed fraction quartiles (linear interpolation) on predictor subset only. Bins ordered low-to-high observed coverage; ties assigned to right bin. Opposite subset supplies outcomes.",
    conditioned="Absolute real-synthetic difference in unweighted observed cell-summary means, percentage points. Nonempty matched bins. Also >=5 cells per bin in every method.",
    aggregation="Absolute deviations before averaging. Equal bins within direction; equal directions within subclass; equal available subclasses per summary; technical seeds averaged last (min and max, no CI). Common comparison spans all models and seeds for the corresponding split/metric/sensitivity. Method-specific records retained.",
    source="Real only: source_dataset groups with at least 10 paired cells; ordinal source within class. No synthetic sources assumed. Descriptive, not adjusted or causal.",
    paired="Primary: same seed and exact mask from GZC, plus its independently sampled synthetic ZOIB values. Archived controls: K=8 mask replay following training-notebook RNG and order, paired to archived Independent ZOIB within subclass by file order.",
    lower_bound="All windows: target-quota-weighted absolute difference between train and heldout mean missing rate within subclass. Applies in population to generators preserving training window missing probabilities; not a finite-draw lower bound.",
    metrics=["mean", "zero", "one"],
    units="Raw proportions and Spearman rho; absolute conditional curve errors and shift bound reported in percentage points.",
)


def string(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def read_column(node):
    if isinstance(node, h5py.Group):
        codes = node["codes"][:]
        assert (codes >= 0).all(), "Missing categorical code"
        return np.asarray([string(x) for x in node["categories"][:]])[codes]
    return np.asarray([string(x) for x in node[:]])


def extract(path, need_src=False):
    with h5py.File(path) as h:
        labels = read_column(h["obs/Subclass"])
        src = (
            read_column(h["obs/source_dataset"])
            if need_src and "source_dataset" in h["obs"]
            else np.repeat("", len(labels))
        )
        axis = h["var"][string(h["var"].attrs["_index"])][:]
        x = h["X"]
        if not isinstance(x, h5py.Dataset) or x.shape != (len(labels), len(axis)):
            raise ValueError(f"Unexpected matrix layout: {path}")
    return labels, src, axis


def halves(axis):
    cache = {}
    bits = []
    h = hashlib.sha256()
    for raw in axis:
        w = string(raw)
        h.update((w + "\n").encode())
        m = re.fullmatch(r"([^_:]+)[_:](\d+)[_-](\d+)", w)
        if m is None or int(m[2]) < 1:
            raise ValueError(f"Cannot parse 1-based window {w!r}")
        key = m[1] + ":" + str((int(m[2]) - 1) // 1_000_000)
        if key not in cache:
            cache[key] = hashlib.sha256(key.encode()).digest()[0] % 2
        bits.append(cache[key])
    b = np.array(bits, dtype=bool)
    assert 0 < b.sum() < len(b)
    return (~b, b), dict(
        axis_sha256=h.hexdigest(),
        blocks=len(cache),
        n_A=int((~b).sum()),
        n_B=int(b.sum()),
        assignment_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
    )


def summarize(
    path, axis, quota=None, train=False, real=False, extra_missing=None, retain_mask=False
):
    labels, src, v = extract(path, real)
    assert np.array_equal(v, axis), f"Window mismatch {path}"
    if quota is not None:
        assert Counter(labels) == quota, f"Subclass quota mismatch: {path}"
    n, d = len(labels), len(axis)
    ret = {"label": labels, "src": src}
    for h in "AB":
        ret[h + "_cov"] = np.empty(n)
        if not train:
            for summ in S:
                ret[h + "_" + summ] = np.empty(n)
    ret["miss"] = np.empty(n)
    mask = np.empty((n, d), bool) if retain_mask else None
    with h5py.File(path) as f:
        x = f["X"]
        batch = x.chunks[0] if x.chunks else 16
        for lo in range(0, n, batch):
            sl = slice(lo, min(n, lo + batch))
            z = x[sl]
            assert not np.isinf(z).any() and not ((z < 0) | (z > 1)).any(), (
                f"Invalid fractions in {path}"
            )
            miss = np.isnan(z)
            if extra_missing is not None:
                assert not miss.any(), "Input expected complete"
                miss = extra_missing[sl]
            if mask is not None:
                mask[sl] = miss
            ret["miss"][sl] = miss.mean(1)
            for h, sel in zip("AB", subset):
                obs = ~miss[:, sel]
                cnt = obs.sum(1)
                ret[h + "_cov"][sl] = cnt / sel.sum()
                if train:
                    continue
                vals = z[:, sel]
                vals[~obs] = 0.0
                denom = np.where(cnt > 0, cnt, np.nan)
                ret[h + "_mean"][sl] = vals.sum(1, dtype=np.float64) / denom
                ret[h + "_zero"][sl] = ((vals == 0) & obs).sum(1) / denom
                ret[h + "_one"][sl] = (vals == 1).sum(1) / denom
    return pd.DataFrame(ret), mask


def replay_mask(lab, training, miss, order, seed):
    mask = np.empty((len(lab), miss.shape[1]), bool)
    for j, c in enumerate(order):
        indices = np.flatnonzero(lab == c)
        idx = np.flatnonzero(training.label.values == c)
        ix = idx[np.argsort(training.miss.values[idx], kind="stable")]
        rng = np.random.default_rng([seed, j, 1357])
        row = rng.integers(len(ix), size=len(indices))
        probs = np.stack([miss[g].mean(0) for g in np.array_split(ix, min(8, len(ix)))])
        grp = np.empty(len(ix), int)
        for t, g in enumerate(np.array_split(np.arange(len(ix)), len(probs))):
            grp[g] = t
        for k in range(0, len(row), 16):
            js = indices[k : k + 16]
            mask[js] = rng.random((len(js), miss.shape[1])) < probs[grp[row[k : k + 16]]]
    return mask


def correlation(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3:
        return n, np.nan, "n<3"
    if np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return n, np.nan, "constant"
    return n, float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]), "ok"


def measure(name, method, seed, df, train, order, records):
    for label in order:
        a = df[df.label == label]
        tr = train[train.label == label]
        assert len(tr)
        for p, q in [("A", "B"), ("B", "A")]:
            cov = a[p + "_cov"].to_numpy()
            cuts = np.quantile(tr[p + "_cov"], [0.25, 0.5, 0.75], method="linear")
            strata = np.searchsorted(cuts, cov, side="right")
            key = dict(split=name, method=method, seed=seed, subclass=label, direction=p + "to" + q)
            for metric in S:
                y = a[q + "_" + metric].to_numpy()
                n, r, reason = correlation(1 - cov, y)
                records["correlation"].append(
                    {**key, "metric": metric, "n": n, "rho": r, "reason": reason}
                )
                if method == "Real" and a.src.nunique() > 1:
                    for si, (_, ix) in enumerate(a.groupby("src", sort=True).indices.items()):
                        n, rs, reason = correlation(1 - cov[ix], y[ix])
                        if n >= 10:
                            records["real_source"].append(
                                {
                                    **key,
                                    "metric": metric,
                                    "source_ordinal": si,
                                    "n": n,
                                    "rho": rs,
                                    "reason": reason,
                                }
                            )
                for k in range(4):
                    idx = strata == k
                    ok = idx & np.isfinite(y)
                    n = int(ok.sum())
                    records["quartiles"].append(
                        {
                            **key,
                            "metric": metric,
                            "quartile": k + 1,
                            "q25": cuts[0],
                            "q50": cuts[1],
                            "q75": cuts[2],
                            "n_train": int(
                                (np.searchsorted(cuts, tr[p + "_cov"], side="right") == k).sum()
                            ),
                            "n_in_bin": int(idx.sum()),
                            "n": n,
                            "mean": float(y[ok].mean()) if n else np.nan,
                            "coverage": float(cov[ok].mean()) if n else np.nan,
                        }
                    )


def run_split(name, paths, training, stage, base):
    global subset
    real = matrix_path(paths["真实留出"])
    gaussian = matrix_path(paths["条件Gaussian"])
    zoib = matrix_path(paths["Independent ZOIB"])
    lab, _, axis = extract(real)
    quota = Counter(lab)
    order = sorted(quota, key=lambda c: (-quota[c], c))
    subset, meta = halves(axis)
    print("start", name, meta, flush=True)
    rec = {k: [] for k in ["correlation", "real_source", "quartiles", "shift"]}
    tr, missing = summarize(training, axis, train=True, retain_mask=stage == "archived")
    target, _ = summarize(real, axis, quota, real=True)
    inputs = [str(training), str(real)]
    total = len(target)
    for c in order:
        a = tr.loc[tr.label == c, "miss"]
        b = target.loc[target.label == c, "miss"]
        rec["shift"].append(
            dict(
                split=name,
                subclass=c,
                train_n=len(a),
                heldout_n=len(b),
                weight=len(b) / total,
                train_missing=float(a.mean()),
                heldout_missing=float(b.mean()),
                shift_pp=100 * (b.mean() - a.mean()),
                bound_pp=100 * abs(b.mean() - a.mean()),
            )
        )
    measure(name, "Real", 0, target, tr, order, rec)
    for seed in [42, 43, 44] if stage == "primary" else [42]:
        g = gaussian.with_name(str(seed) + "_D.h5ad") if stage == "primary" else gaussian
        if stage == "primary":
            assert gaussian.name == "42_D.h5ad"
            gz = base / name / f"{seed}_GZC.h5ad"
            z = base / name / f"{seed}_ZOIB.h5ad"
            cop, mask = summarize(gz, axis, quota, retain_mask=True)
            assert np.array_equal(cop.label.values, lab)
            assert np.array_equal(extract(z)[0], cop.label.values)
            measure(name, "GZC", seed, cop, tr, order, rec)
            inputs.append(str(gz))
        else:
            z = zoib
            zlab = extract(z)[0]
            assert Counter(zlab) == quota
            mask = replay_mask(zlab, tr, missing, order, seed)
        ctrl, _ = summarize(z, axis, quota, extra_missing=mask)
        if stage == "primary":
            assert np.array_equal(ctrl["miss"], cop["miss"])
        measure(name, "K8", seed, ctrl, tr, order, rec)
        generated, _ = summarize(g, axis, quota)
        measure(name, "simDNAm", seed, generated, tr, order, rec)
        inputs.extend([str(g), str(z)])
        print("summarized", name, seed, flush=True)
    meta.update(
        inputs=[dict(path=Path(x).name, bytes=Path(x).stat().st_size) for x in inputs],
        training_n=len(tr),
        heldout_n=len(lab),
        subclasses=len(order),
    )
    return rec, meta


def compare(frame, kind, min_n):
    index = ["split", "metric", "subclass", "direction"] + (["quartile"] if kind == "curve" else [])
    v = "rho" if kind == "rho" else "mean"
    data = frame[frame.method != "Real"].merge(
        frame.loc[frame.method == "Real", index + [v, "n"]].rename(
            columns={v: "target", "n": "real_n"}
        ),
        on=index,
        validate="many_to_one",
    )
    data["eligible"] = (
        (data.n >= min_n) & (data.real_n >= min_n) & np.isfinite(data[v]) & np.isfinite(data.target)
    )
    data["common"] = data.groupby(index).eligible.transform("all")
    data["error"] = abs(data[v] - data.target) * (1 if kind == "rho" else 100)
    data["kind"] = kind
    data["min_n"] = min_n
    return data


def aggregate(comps):
    results = []
    detail = []
    fields = ["split", "method", "seed", "metric"]
    for d in comps:
        for support in ["eligible", "common"]:
            use = d[d[support]].copy()
            if not len(use):
                continue
            column = "rho" if d.kind.iloc[0] == "rho" else "mean"
            stat = use[fields + ["subclass", "direction", "error", "target", column]].rename(
                columns={column: "generated"}
            )
            stat = (
                stat.groupby(fields + ["subclass", "direction"], as_index=False)
                .mean(numeric_only=True)
                .groupby(fields + ["subclass"], as_index=False)
                .mean(numeric_only=True)
            )
            agg = stat.groupby(fields, as_index=False).agg(
                mae=("error", "mean"),
                avg_target=("target", "mean"),
                avg_generated=("generated", "mean"),
                n_subclass=("subclass", "size"),
            )
            agg = agg.merge(use.groupby(fields).size().rename("n_units").reset_index(), on=fields)
            for out, l in [(agg, results), (stat, detail)]:
                out["kind"] = d.kind.iloc[0]
                out["min_n"] = d.min_n.iloc[0]
                out["support"] = support
                l.append(out)
    return pd.concat(results, ignore_index=True), pd.concat(detail, ignore_index=True)


def finish(records, dest):
    frames = {k: pd.DataFrame(v) for k, v in records.items()}
    for k, f in frames.items():
        if f.empty:
            f = pd.DataFrame(
                columns=[
                    "split",
                    "method",
                    "seed",
                    "subclass",
                    "direction",
                    "metric",
                    "source_ordinal",
                    "n",
                    "rho",
                    "reason",
                ]
            )
        f.to_csv(dest / (k + ".csv"), index=False)
    sh = frames["shift"].assign(
        weighted_bound_pp=lambda d: d.weight * d.bound_pp,
        weighted_shift_pp=lambda d: d.weight * d.shift_pp,
    )
    sh.groupby("split", as_index=False).agg(
        bound_pp=("weighted_bound_pp", "sum"), signed_mean_shift_pp=("weighted_shift_pp", "sum")
    ).to_csv(dest / "shift_summary.csv", index=False)
    comps = [compare(frames["correlation"], "rho", n) for n in (3, 10)] + [
        compare(frames["quartiles"], "curve", n) for n in (1, 5)
    ]
    for k in ["rho", "curve"]:
        pd.concat([c for c in comps if c.kind.iloc[0] == k]).to_csv(
            dest / (k + "_pairing.csv"), index=False
        )
    summary, detail = aggregate(comps)
    summary.to_csv(dest / "seed_summary.csv", index=False)
    detail.to_csv(dest / "subclass_summary.csv", index=False)
    report(summary, dest)


def report(summary, dest):
    """按共同支持汇总三个指标，并分别报告跨划分均值或生成种子范围。"""
    by = ["split", "method", "metric", "kind", "min_n", "support"]
    combined = summary.groupby(by, as_index=False).agg(
        error=("mae", "mean"),
        seed_min=("mae", "min"),
        seed_max=("mae", "max"),
        n_seeds=("seed", "nunique"),
        min_classes=("n_subclass", "min"),
        max_classes=("n_subclass", "max"),
        min_units=("n_units", "min"),
        max_units=("n_units", "max"),
        target=("avg_target", "mean"),
        generated=("avg_generated", "mean"),
    )
    combined.to_csv(dest / "summary.csv", index=False)
    common = combined[combined.support == "common"]
    keys = ["split", "kind", "min_n", "method"]
    core = common.pivot(index=keys, columns="metric", values="error").reset_index()
    metrics = ["mean", "zero", "one"]
    core["macro_three"] = core[metrics].mean(axis=1)
    counts = common.groupby(keys, as_index=False).agg(
        classes_low=("min_classes", "min"),
        classes_high=("max_classes", "max"),
        units_low=("min_units", "min"),
        units_high=("max_units", "max"),
    )
    core = core.merge(counts, on=keys, validate="one_to_one")
    core.to_csv(dest / "core_joint.csv", index=False)
    print(core.to_string(index=False))
    if core.split.nunique() > 1:
        macro = core.groupby(keys[1:])[metrics + ["macro_three"]].mean()
        macro.to_csv(dest / "macro_splits.csv")
    else:
        per_seed = summary[summary.support == "common"].groupby(keys + ["seed"]).mae.mean()
        per_seed.groupby(["method", "kind", "min_n"]).agg(["mean", "min", "max"]).to_csv(
            dest / "macro_three_seed_range.csv"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=["archived", "primary"], required=True)
    parser.add_argument("--baseline", type=Path, default=OUTPUTS / "icml_runs/grouped")
    parser.add_argument(
        "--inputs",
        type=Path,
        default=PROJECT / "outputs/reports/simdnam_gaussian_benchmark/inputs.json",
    )
    a = parser.parse_args()
    t = time.monotonic()
    a.output = check_output(matrix_path(a.output) if a.output else OUTPUTS / "icml_runs" / a.stage)
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(a.inputs.read_text(encoding="utf8"))
    allrec = {k: [] for k in ["correlation", "real_source", "quartiles", "shift"]}
    manifest = {
        "protocol": PROTOCOL,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "stage": a.stage,
        "splits": {},
    }
    (a.output / "protocol.json").write_text(
        json.dumps(PROTOCOL, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split in STAGES[:1] if a.stage == "primary" else STAGES:
        start = time.monotonic()
        rec, meta = run_split(
            split,
            cfg["scenarios"][split],
            matrix_path(cfg["training"][split]),
            a.stage,
            matrix_path(a.baseline),
        )
        for k, v in rec.items():
            allrec[k].extend(v)
        meta["seconds"] = time.monotonic() - start
        manifest["splits"][split] = meta
    finish(allrec, a.output)
    manifest.update(elapsed_seconds=time.monotonic() - t)
    (a.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
