"""复用文中原 A1/A2/A3 计算；另报共同有效的逐窗分布误差。"""

from pathlib import Path
import argparse, sys, numpy as np, pandas as pd, anndata as ad, hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.paths import OUTPUTS, PROJECT, check_output, matrix_path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--inputs",
    type=Path,
    default=PROJECT / "outputs/reports/simdnam_gaussian_benchmark/inputs.json",
)
parser.add_argument("--out", type=Path, default=OUTPUTS / "icml_runs/grouped")
args = parser.parse_args()
S = "Liu2023-cell"
OUTPUT = check_output(matrix_path(args.out) / S)
from data.evaluation import natural_reference_statistics, read_labels
from evaluate.任务一.A1.metrics import column_wasserstein_1, endpoint_inflation_error
from evaluate.任务一.A2.genomic_distance import genomic_distance_error, DISTANCE_ERROR_COLUMN
from evaluate.任务一.A3.evaluate import run_a3

start = time.time()


def log(*args):
    print(round(time.time() - start, 1), *args, flush=True)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, info):
    (OUTPUT / name).write_text(
        json.dumps(info, ensure_ascii=False, indent=2, default=lambda x: x.item()), encoding="utf8"
    )


training = "训练参照"
real = "真实数据"
ip = json.loads(args.inputs.read_text(encoding="utf-8"))
ab = matrix_path(ip["scenarios"][S]["条件Gaussian"]).parent
paths = {
    training: matrix_path(ip["training"][S]),
    real: matrix_path(ip["scenarios"][S]["真实留出"]),
}
keys = {f"{seed}_{arm}": (seed, arm) for seed in [42, 43, 44] for arm in ("ZOIB", "GZC", "D", "F")}
paths.update(
    {m: (ab if arm in ["D", "F"] else OUTPUT) / f"{m}.h5ad" for m, (seed, arm) in keys.items()}
)
names = list(keys)
d = 272544
assert (OUTPUT / "generation_done.json").is_file()
scoring_files = [
    "evaluate/任务一/A1/metrics.py",
    "evaluate/任务一/A2/genomic_distance.py",
    "evaluate/任务一/A3/evaluate.py",
    "evaluate/任务一/A3/metrics.py",
    "data/evaluation.py",
    "simDNAm/内部固定区域对.csv",
]
save("scorer_hashes.json", {k: digest(PROJECT / k) for k in scoring_files})


def get(name):
    p = paths[name]
    sha = digest(p)
    if name in keys and keys[name][1] in ["GZC", "ZOIB"]:
        assert sha == json.loads((OUTPUT / f"{name}.json").read_text())["sha256"]
    obj = ad.read_h5ad(p)
    assert obj.n_vars == d
    log("loaded", name, obj.shape)
    return name, obj, sha


with ThreadPoolExecutor(max_workers=4) as pool:
    collections = list(pool.map(get, paths))
data = {k: o for k, o, h in collections}
save(
    "input_audit.json",
    {
        k: dict(path=paths[k].name, sha256=h, nrows=o.n_obs, ncols=o.n_vars)
        for k, o, h in collections
    },
)
rows = {k: np.arange(v.n_obs) for k, v in data.items()}
labels = {k: read_labels(v, rows[k]) for k, v in data.items()}
counts = pd.Series(labels[real]).value_counts()
classes = sorted(counts.index)
idx = {k: {c: np.flatnonzero(v == c) for c in classes} for k, v in labels.items()}
assert all(data[k].var_names.equals(data[real].var_names) for k in paths)
assert all(np.array_equal(np.sort(labels[k]), np.sort(labels[real])) for k in names)
rates = {}
totals = {}
for name in [real] + names:
    arr = data[name].X
    lengths = np.zeros(len(arr), np.int64)
    mn = zero = one = 0
    for left in range(0, len(arr), 64):
        block = arr[left : left + 64]
        lengths[left : left + len(block)] = np.isfinite(block).sum(axis=1)
        zero += int((block == 0).sum())
        one += int((block == 1).sum())
    rates[name] = 1 - lengths / d
    totals[name] = np.array([zero, one, lengths.sum()])
mstats = [
    dict(
        method=m,
        subclass=c,
        n=int(counts[c]),
        cell_W1_pp=100 * wasserstein_distance(rates[real][idx[real][c]], rates[m][idx[m][c]]),
        missing_pp=100 * rates[m][idx[m][c]].mean(),
    )
    for m in names
    for c in classes
]
mstats = pd.DataFrame(mstats)
mstats.to_csv(OUTPUT / "cell_by_subclass.csv", index=False)
previous = pd.read_csv(PROJECT / "outputs/reports/缺失率量化/mask.csv.gz")
previous = previous[previous["划分"] == S]
for m, c, n, v, pm in mstats.itertuples(index=False, name=None):
    s, a = keys[m]
    if a == "GZC":
        rec = previous[
            (previous["种子"].astype(int) == s)
            & (previous["亚类"] == c)
            & (previous["方法"] == "K8")
        ].iloc[0]
        assert abs(rec["条件W1"] - v) < 1e-8 and abs(rec["合成缺失率"] - pm) < 1e-8
log("matching K8 masks verified for all 66 subclass-seeds")
t1 = time.time()
all_classes = []


def per_class(c):
    chosen = [real] + names
    acc = np.zeros((len(names), 4), np.float64)
    for i in range(0, d, 8192):
        realv = np.asarray(data[real].X[idx[real][c], i : i + 8192], dtype=np.float64)
        xs = [realv] + [
            np.asarray(data[k].X[idx[k][c], i : i + 8192], dtype=np.float64) for k in names
        ]
        keep = np.logical_and.reduce([np.isfinite(x).any(0) for x in xs])
        for j, k in enumerate(names):
            arr = column_wasserstein_1(realv, xs[j + 1])
            ok = np.isfinite(arr)
            assert ok[keep].all()
            acc[j] += np.array([arr[ok].sum(), ok.sum(), arr[keep].sum(), keep.sum()])
    log("A1 coverage", c, len(idx[real][c]), int(acc[0, 3]))
    return [
        dict(
            method=k,
            subclass=c,
            n=int(counts[c]),
            W1_available=acc[j, 0] / acc[j, 1],
            n_windows_available=int(acc[j, 1]),
            W1_common=acc[j, 2] / acc[j, 3],
            n_windows_common=int(acc[j, 3]),
        )
        for j, k in enumerate(names)
    ]


column_wasserstein_1(np.ones((4, 5)), np.ones((4, 5)))
with ThreadPoolExecutor(max_workers=4) as pool:
    for records in pool.map(per_class, sorted(classes, key=lambda c: -counts[c])):
        all_classes += records
a1 = pd.DataFrame(all_classes)
a1.to_csv(OUTPUT / "A1_by_subclass.csv", index=False)
log("A1 done", time.time() - t1)
t2 = time.time()
a2, spatial = genomic_distance_error(
    data,
    rows,
    names,
    d,
    seed=42,
    excluded_pairs_csv=PROJECT / "simDNAm/内部固定区域对.csv",
    match_source=True,
    min_cells=100,
    autosome_count=19,
)
save("distance_protocol.json", spatial)
assert len(spatial["有效亚类"]) == 3
prof = []
for x in spatial["分层结果"]:
    vals = x["各层平均 Pearson"]
    cc = x["共同有效区域对数"]
    for j, v in enumerate(vals):
        prof.append(
            dict(
                method=x["方法"],
                subclass=x["亚类"],
                bin_index=j,
                n=int(cc[j]),
                r=v,
                excess=v - vals[-1],
            )
        )
pd.DataFrame(prof).to_csv(OUTPUT / "distance_by_subclass.csv", index=False)
adj = pd.DataFrame(prof).query("bin_index == 0").groupby("method").excess.mean()
log("A2 done", time.time() - t2)
t3 = time.time()
with threadpool_limits(limits=4):
    fill, anova = natural_reference_statistics(data[training], rows[training], d)
    a3, pca = run_a3(
        data,
        rows,
        names,
        fill,
        anova,
        OUTPUT,
        dict(a3_top_regions=50000, pca_components=50, seed=42, milisi_neighbors=30),
        summary_only=True,
    )
save("pca_protocol.json", pca)
a3.to_csv(OUTPUT / "miLISI.csv", index=False)
log("A3 done", time.time() - t3)
result = []
for m in names:
    seed, arm = keys[m]
    aa = a1[a1.method == m]
    mm = mstats[mstats.method == m]
    result.append(
        dict(
            split=S,
            seed=seed,
            method=arm,
            observed_W1_common=np.average(aa.W1_common, weights=aa.n),
            observed_W1_paper=np.average(aa.W1_available, weights=aa.n),
            endpoint_error_pp=endpoint_inflation_error(totals[real], totals[m]),
            cell_W1_pp=np.average(mm.cell_W1_pp, weights=mm.n),
            distance_error=a2.set_index("方法").loc[m, DISTANCE_ERROR_COLUMN],
            adjacent_excess=adj[m],
            real_adjacent_excess=adj["真实留出"],
            miLISI=a3.set_index("方法").loc[m, "miLISI"],
        )
    )
result = pd.DataFrame(result)
assert result.shape[0] == 12 and not result.isna().any().any()
result.to_csv(OUTPUT / "all_seed_metrics.csv", index=False)
summary = result.drop(columns=["split", "seed"]).groupby("method").agg(["mean", "std"])
summary.columns = ["_".join(x) for x in summary.columns]
summary.to_csv(OUTPUT / "summary.csv")
print(summary.T.to_string(), flush=True)
save(
    "score_done.json",
    dict(
        elapsed_seconds=time.time() - start,
        generation_seeds=[42, 43, 44],
        common_windows=int(a1[a1.method == names[0]].n_windows_common.sum()),
        distance_subclasses=spatial["有效亚类"],
        validation="66 K8 matched with archived metrics, exact axis and quota checks across all 12 matrices",
    ),
)
