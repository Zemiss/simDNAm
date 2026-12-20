"""Liu2023 原始训练外层 4675 行。仅重拟合统计生成器，无任何神经网络。"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, time, math, sys
import numpy as np, pandas as pd, torch, anndata as ad
from scipy.special import betainc, betaincinv, ndtri
import archived_components as ac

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
SPLIT = "Liu2023-cell"
out = check_output(matrix_path(args.out) / SPLIT)
inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
paths = {name: matrix_path(path) for name, path in inputs["scenarios"][SPLIT].items()}
trainfile = matrix_path(inputs["training"][SPLIT])
targetfile = paths["真实留出"]
seed = 42
seeds = (42, 43, 44)
gamma = 1.5
rank = 32
device = "cuda:0"
start = time.time()


def log(*a):
    print(round(time.time() - start, 1), *a, flush=True)


def hashfile(p):
    with Path(p).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def write(name, obj):
    p = out / name
    j = p.with_suffix(".tmp.json")
    j.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    j.replace(p)


def publish(values, arm, k):
    dest = out / f"{k}_{arm}.h5ad"
    assert not dest.exists() and values.shape == (n, d) and values.dtype == np.float32
    assert (
        np.isfinite(values).any(axis=1).all()
        and not np.isinf(values).any()
        and np.nanmin(values) >= 0
        and np.nanmax(values) <= 1
    )
    if arm == "ZOIB":
        assert np.isfinite(values).all()
    obs = pd.DataFrame({"Subclass": targets, "origin": "Synthetic", "generator": arm}, index=names)
    tmp = dest.with_suffix(".partial.h5ad")
    ad.AnnData(values, obs=obs, var=axis.copy()).write_h5ad(tmp, compression="lzf")
    tmp.replace(dest)
    write(
        f"{k}_{arm}.json",
        dict(
            seed=k,
            method=arm,
            ncells=n,
            nwindows=d,
            sha256=hashfile(dest),
            elapsed_seconds=time.time() - start,
        ),
    )
    log("published", dest.name)


def stats(x):
    x = x.astype(np.float64)
    interior = (x > 0) & (x < 1)
    counts = interior.sum(0)
    denom = np.maximum(counts, 1)
    mean = np.where(interior, x, 0).sum(0) / denom
    variance = np.where(interior, (x - mean) ** 2, 0).sum(0) / denom
    concentration = mean * (1 - mean) / np.maximum(variance, 1e-12) - 1
    usable = (counts >= 2) & (variance > 1e-12) & (concentration > 0)
    return np.stack(
        [
            (x == 0).mean(axis=0),
            (x == 1).mean(axis=0),
            np.where(usable, mean * concentration, 1),
            np.where(usable, (1 - mean) * concentration, 1),
            mean,
            usable,
        ]
    )


def normal_scores(k, left, right):
    idx = np.flatnonzero(tcode == k)
    x = raw[idx, left:right]
    zero, one, a, b, mean, ok = params[k, :, left:right]
    obs = np.isfinite(x)
    codes = np.where(~obs, 0, np.where(x == 0, 1, np.where(x == 1, 2, 3))).astype(np.uint8)
    prob = np.broadcast_to(zero, x.shape).copy()
    hi = codes == 2
    prob[hi] = np.broadcast_to(1.0 - one, x.shape)[hi]
    rr, cc = np.where(codes == 3)
    frac = betainc(a[cc], b[cc], x[rr, cc])
    # 内部值退化时只在均值点质量对应的区间内随机化。插补值不参与观测残差拟合。
    tied = ok[cc] == 0
    frac[tied] = np.random.default_rng([42, 187, k, left]).random(int(tied.sum()))
    prob[rr, cc] += (1.0 - zero[cc] - one[cc]) * frac
    bounds = ndtri(np.clip(prob, 3e-7, 1.0 - 3e-7)).astype(np.float32)
    bounds[~obs] = 0
    return idx, bounds, codes, int(tied.sum())


def zoib_residuals():
    edges = torch.empty(raw.shape, device=device, dtype=torch.float16)
    codes = torch.empty_like(edges, dtype=torch.uint8)
    residual = torch.empty_like(edges)
    gids = torch.as_tensor(tcode, device=device)
    ties = 0
    with ThreadPoolExecutor(max_workers=8) as tp:
        for left in range(0, d, 2048):
            right = min(left + 2048, d)
            zz = np.empty((len(raw), right - left), np.float32)
            ss = np.empty_like(zz, dtype=np.uint8)
            for idx, values, states, tied in tp.map(
                lambda k: normal_scores(k, left, right), range(len(levels))
            ):
                zz[idx] = values
                ss[idx] = states
                ties += tied
            assert np.array_equal(ss > 0, np.isfinite(raw[:, left:right]))
            assert np.isfinite(zz).all()
            z = torch.as_tensor(zz, device=device)
            state = torch.as_tensor(ss, device=device)
            edges[:, left:right] = z
            codes[:, left:right] = state
            logpdf = -0.5 * (z.square() + math.log(2 * math.pi))
            z = torch.where(
                state == 1,
                -(logpdf - torch.special.log_ndtr(z)).exp(),
                torch.where(state == 2, (logpdf - torch.special.log_ndtr(-z)).exp(), z),
            )
            for k in range(len(levels)):
                pos = gids == k
                q = z[pos]
                keep = state[pos] != 0
                dev = (q * keep).sum(0) / keep.sum(0).clamp_min(1)
                z[pos] = torch.where(keep, q - dev, 0.0)
            residual[:, left:right] = (z / z.square().mean(0).sqrt().clamp(0.5, 1.0)).half()
            if left % (2048 * 16) == 0:
                log("observed-only PIT", right, d)
    write(
        "fit_eligibility.json",
        dict(training_observed=int(np.isfinite(raw).sum()), randomized_interior_atoms=ties),
    )
    return edges, codes, residual


def grouped(k):
    mask = np.empty((n, d), bool)
    for j, label in enumerate(order):
        ix = np.flatnonzero(targets == label)
        missing = ~np.isfinite(raw[labels == label])
        missing = missing[np.argsort(missing.sum(axis=1), kind="stable")]
        rng = np.random.default_rng([k, j, 1357])
        selected = rng.integers(len(missing), size=len(ix))
        uniform = rng.random((len(ix), d))
        for block in np.array_split(np.arange(len(missing)), min(8, len(missing))):
            hit = (selected >= block[0]) & (selected <= block[-1])
            if hit.any():
                mask[ix[hit]] = uniform[hit] < missing[block[0] : block[-1] + 1].mean(0)
    return mask


def inverse(group):
    ix = np.flatnonzero(gcode == group)
    u = uniform[ix]
    p0, p1, a, b, mean, ok = params[group, :, left:right]
    result = np.broadcast_to(mean, u.shape).copy().astype(np.float32)
    low = u < p0
    high = u >= 1.0 - p1
    result[low] = 0
    result[high & ~low] = 1
    rr, cc = np.where(~(low | high) & (ok > 0))
    q = (u[rr, cc] - p0[cc]) / np.maximum(1.0 - p0[cc] - p1[cc], 1e-14)
    result[rr, cc] = betaincinv(a[cc], b[cc], np.clip(q, 1e-12, 1.0 - 1e-12))
    return ix, result


if not torch.cuda.is_available():
    raise RuntimeError("拟合分组基线需要可用的 CUDA 设备")
out.mkdir(exist_ok=True, parents=True)
log("device", torch.cuda.get_device_name(0))
protocol = {
    "split": SPLIT,
    "seed": seed,
    "generation_seeds": seeds,
    "gamma": gamma,
    "rank": rank,
    "steps": 480,
    "groups": 8,
    "covariates": "Subclass only; no observation values from heldout used in fitting",
    "training": "Full outer training 4675 for ZOIB moments and copula. Paired archived Gaussian/no-latent use 4206 for internal fitting, 469 for validation, same outer training.",
    "grouped_mask": "Original K=8 stable ranking, integer training row then independent uniforms seeded [seed, subclass order by decreasing heldout count then name, 1357], mask independent of value noise.",
    "ZOIB": "Per-window training median fill, fallback median of finite training medians. Subclass endpoint frequencies, interior population moment beta, point at mean if singular.",
    "fit": "Baseline-specific X-oriented CDF on genuinely observed train coordinates only, truncated probit at 3e-7; singular interior values use fixed randomized PIT inside atom. Original rank-32 initialization and mixed pair log-likelihood, 480 steps; no copied weights.",
    "panel": "Original 10kb common A2 pair scorer, 100 cells per subclass, 30 jointly observed cells/pair; exclude model selection pairs; all 4 arms x 3 seeds; A1 additionally common finite windows; A3 train PCA; cell W1 within subclass, weighted by heldout quota.",
    "code_sha256": {p.name: hashfile(p) for p in Path(__file__).parent.glob("*.py")},
    "device": torch.cuda.get_device_name(0),
    "torch": str(torch.__version__),
    "numpy": np.__version__,
}
if (out / "protocol.json").exists():
    old = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    assert all(
        old[k] == json.loads(json.dumps(protocol))[k]
        for k in ["gamma", "rank", "groups", "steps", "generation_seeds"]
    )
else:
    write("protocol.json", protocol)
real = ad.read_h5ad(targetfile, backed="r")
axis = real.var.copy()
names = real.obs_names.copy()
n, d = real.shape
targets = real.obs.Subclass.astype(str).to_numpy()
real.file.close()
train = ad.read_h5ad(trainfile)
assert train.var_names.equals(axis.index)
assert not len(train.obs_names.intersection(names))
raw = np.asarray(train.X, dtype=np.float32)
assert raw.shape == (4675, 272544) and (n, d) == (1169, 272544)
labels = train.obs.Subclass.astype(str).to_numpy()
levels = np.unique(labels)
tcode = np.searchsorted(levels, labels)
gcode = np.searchsorted(levels, targets)
counts = pd.Series(targets).value_counts()
order = sorted(counts.index, key=lambda a: (-counts[a], a))
assert set(levels) == set(order) and len(levels) == 22
log("loaded train and heldout axis")
med = np.full(d, np.nan, dtype=np.float32)


def median(i):
    x = raw[:, i : i + 1024]
    good = np.isfinite(x).any(axis=0)
    med[i : i + 1024][good] = np.nanmedian(x[:, good], axis=0)


with ThreadPoolExecutor(max_workers=6) as tp:
    list(tp.map(median, range(0, d, 1024)))
med[~np.isfinite(med)] = np.median(med[np.isfinite(med)])
filled = np.empty_like(raw)
params = np.empty((len(levels), 6, d), dtype=np.float64)
for k in range(len(levels)):
    ids = np.flatnonzero(tcode == k)
    for left in range(0, d, 2048):
        right = min(left + 2048, d)
        x = raw[ids, left:right]
        xx = np.where(np.isfinite(x), x, med[left:right])
        filled[ids, left:right] = xx
        params[k, :, left:right] = stats(xx)
assert np.isfinite(params).all()
log("fitted exact ZOIB", hashlib.sha256(params.tobytes()).hexdigest())
if not (out / "42_ZOIB.h5ad").exists():
    z = ad.read_h5ad(paths["Independent ZOIB"])
    assert z.var_names.equals(axis.index)
    labs = z.obs.Subclass.astype(str).to_numpy()
    assert sorted(labs) == sorted(targets)
    indices = np.empty(n, dtype=np.int64)
    for label in levels:
        indices[targets == label] = np.flatnonzero(labs == label)
    write(
        "legacy_zoib.json",
        dict(
            path=paths["Independent ZOIB"].name,
            sha256=hashfile(paths["Independent ZOIB"]),
            subclass_order_equal=bool(np.array_equal(labs, targets)),
            pairing="stable within-subclass alignment by target quota",
        ),
    )
    publish(np.asarray(z.X, dtype=np.float32)[indices], "ZOIB", 42)
    del z
weights = out / "rank32.pt"
if not weights.exists():
    ac.fit_copula(zoib_residuals, trainfile, weights, device, rank, seed)
w = torch.load(weights, map_location="cpu", weights_only=True)["载荷"].to(device)
assert w.shape == (d, 32) and torch.isfinite(w).all()
log("completed fit", hashfile(weights))
for k in seeds:
    if not (out / f"{k}_GZC.h5ad").exists():
        missing = grouped(k)
        gen = torch.Generator(device=device).manual_seed(k + 152)
        factor = torch.randn((n, 32), device=device, generator=gen)
        vals = np.empty((n, d), np.float32)
        with ThreadPoolExecutor(max_workers=8) as tp:
            for left in range(0, d, 2048):
                right = min(left + 2048, d)
                eps = torch.randn((n, right - left), device=device, generator=gen)
                load = w[left:right] * gamma
                uniform = (
                    torch.special.ndtr(
                        ((factor @ load.T + eps) / (1.0 + load.square().sum(-1)).sqrt()).double()
                    )
                    .cpu()
                    .numpy()
                )
                for ix, xx in tp.map(inverse, range(len(levels))):
                    vals[ix, left:right] = xx
        assert np.isfinite(vals).all()
        vals[missing] = np.nan
        publish(vals, "GZC", k)
        del vals, missing
    if not (out / f"{k}_ZOIB.h5ad").exists():
        vals = ac.independent_zoib(filled, tcode, gcode, seed=k)
        publish(vals, "ZOIB", k)
        del vals
write(
    "generation_done.json",
    {
        "total_seconds": time.time() - start,
        "baseline_fit_sha256": hashfile(weights),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "params_sha256": hashlib.sha256(params.tobytes()).hexdigest(),
    },
)
log("all generation complete")
