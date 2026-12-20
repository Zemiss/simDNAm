"""统一端点评价：只读既有矩阵，输出汇总表与核验记录；无训练、无数值插补。"""

from pathlib import Path
import argparse, json, time, sys, hashlib, platform
from datetime import datetime, timezone
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.paths import OUTPUTS, PROJECT, check_output, matrix_path

SPLITS = ["Liu2023-cell", "Liu2023-10C_190411", "Liu2023-12B_190314", "Liu2021", "Tian2023"]
NAMES = ["Independent ZOIB", "ZOIB + simDNAm mask", "simDNAm"]
KEYS = ["真实留出", "Independent ZOIB", "条件Gaussian"]
SCORE_COLS = [
    "window_exact0_abs_pp",
    "window_exact1_abs_pp",
    "window_exact0_signed_pp",
    "window_exact1_signed_pp",
    "window_endpoints_abs_pp",
    "observed_W1_common",
    "observed_W1_native",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_algorithm():
    a = np.array(
        [[np.nan, 0.4, 1.0, 0.7, 0], [0.5, 0.5, 0.9, 0.1, 0], [np.nan, 0.3, 1.0, 0.4, 1.0]]
    )
    b = np.array(
        [[0.3, np.nan, 0.1, 1.0, 0], [0.2, np.nan, 0.7, 0, 1], [np.nan, np.nan, 0.1, 0.5, 1.0]]
    )
    wd = column_wasserstein_1(a, b)
    for x, y, r in zip(a.T, b.T, wd):
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if not len(x) or not len(y):
            assert np.isnan(r)
        else:
            assert abs(wasserstein_distance(x, y) - r) < 1.0e-12
    assert endpoint_inflation_error(np.array([1, 2, 4]), np.array([1, 3, 4])) == 25.0


def rates(x):
    counts = np.isfinite(x).sum(axis=0)
    raw = np.array([(x == 0.0).sum(axis=0), (x == 1.0).sum(axis=0)])
    return counts, raw, np.divide(raw, counts, out=np.full(raw.shape, np.nan), where=counts > 0)


def run_split(split, config, out, block):
    started = time.monotonic()
    paths = [matrix_path(config["scenarios"][split][k]) for k in KEYS]
    print("START", split, datetime.now(timezone.utc).isoformat(), flush=True)
    data = [ad.read_h5ad(p, backed="r") for p in paths]
    n, d = data[0].shape
    assert data[0].var_names.is_unique and natural_region_count(data[0].var_names) == d
    labels = data[0].obs["Subclass"].astype(str).to_numpy()
    assert all(
        obj.var_names.equals(data[0].var_names)
        and obj.shape == (n, d)
        and not obj.obs.Subclass.isna().any()
        and np.array_equal(labels, obj.obs.Subclass.astype(str).to_numpy())
        for obj in data
    )
    # 顺序对齐只要求亚类标签一致，不假定真实与合成细胞一一对应。
    levels, nums = np.unique(labels, return_counts=True)
    rows = [np.flatnonzero(labels == s) for s in levels]
    counters = np.zeros((len(levels), 3, 5), dtype=np.int64)  # common, pair-valid, Nobs, N0, N1
    totals = np.zeros((len(levels), 3, len(SCORE_COLS)), dtype=np.float64)
    real = np.zeros((len(levels), 3), dtype=np.int64)
    mask_hash = hashlib.sha256()
    for start in range(0, d, block):
        sl = slice(start, min(d, start + block))
        rr, aa, cc = [np.asarray(o.X[:, sl], dtype=np.float64) for o in data]
        for x in [rr, aa, cc]:
            assert not np.isinf(x).any() and not ((x < 0) | (x > 1)).any()
        assert np.isfinite(aa).all()
        mask = np.isfinite(cc)
        bb = np.where(mask, aa, np.nan)
        assert np.array_equal(mask, np.isfinite(bb))
        mask_hash.update(np.packbits(mask.ravel()).tobytes())
        for k, idx in enumerate(rows):
            r = rr[idx]
            rn, rraw, rprob = rates(r)
            real[k] += [rn.sum(), rraw[0].sum(), rraw[1].sum()]
            common = (rn > 0) & (mask[idx].sum(axis=0) > 0)
            for j, arr in enumerate([aa, bb, cc]):
                x = arr[idx]
                xn, xraw, xprob = rates(x)
                pairwise = (rn > 0) & (xn > 0)
                assert np.all(pairwise[common])
                wd = column_wasserstein_1(r, x)
                assert np.array_equal(pairwise, np.isfinite(wd))
                delta = (xprob[:, common] - rprob[:, common]) * 100.0
                amt = np.abs(delta).sum(axis=1)
                counters[k, j] += [
                    common.sum(),
                    pairwise.sum(),
                    xn.sum(),
                    xraw[0].sum(),
                    xraw[1].sum(),
                ]
                totals[k, j] += [
                    amt[0],
                    amt[1],
                    delta[0].sum(),
                    delta[1].sum(),
                    amt.sum(),
                    wd[common].sum(),
                    wd[pairwise].sum(),
                ]
        if start == 0 or (start // block + 1) % 8 == 0 or sl.stop == d:
            print("BLOCK", split, sl.stop, d, round(time.monotonic() - started, 1), flush=True)
    for o in data:
        o.file.close()
    assert (counters[:, :, 0] > 0).all()
    assert np.array_equal(counters[:, 1, 2], counters[:, 2, 2])
    assert np.array_equal(counters[:, 1, 0], counters[:, 1, 1]) and np.array_equal(
        counters[:, 1, 0], counters[:, 2, 1]
    )
    scores = totals / counters[:, :, 0, None]
    scores[:, :, -1] = totals[:, :, -1] / counters[:, :, 1]
    assert np.isfinite(scores).all()
    details = []
    summary = []
    for j, name in enumerate(NAMES):
        for k, sub in enumerate(levels):
            details.append(
                dict(
                    split=split,
                    method=name,
                    subclass=sub,
                    n_cells=nums[k],
                    weight=nums[k] / n,
                    common_windows=counters[k, j, 0],
                    native_windows=counters[k, j, 1],
                    heldout_observed=real[k, 0],
                    heldout_zero=real[k, 1],
                    heldout_one=real[k, 2],
                    observed=counters[k, j, 2],
                    zero=counters[k, j, 3],
                    one=counters[k, j, 4],
                    **dict(zip(SCORE_COLS, scores[k, j])),
                )
            )
        obs, k0, k1 = counters[:, j, 2:].sum(axis=0)
        ro, r0, r1 = real.sum(axis=0)
        signed = (np.array([k0, k1]) / obs - np.array([r0, r1]) / ro) * 100
        endpoint = endpoint_inflation_error(np.array([r0, r1, ro]), np.array([k0, k1, obs]))
        assert abs(endpoint - np.abs(signed).sum()) < 1.0e-12
        summary.append(
            dict(
                split=split,
                method=name,
                n_cells=n,
                n_windows=d,
                n_subclasses=len(levels),
                common_subclass_windows=counters[:, j, 0].sum(),
                native_subclass_windows=counters[:, j, 1].sum(),
                heldout_observed=ro,
                heldout_zero=r0,
                heldout_one=r1,
                observed=obs,
                zero=k0,
                one=k1,
                heldout_p0=r0 / ro,
                heldout_p1=r1 / ro,
                p0=k0 / obs,
                p1=k1 / obs,
                exact0_signed_pp=signed[0],
                exact1_signed_pp=signed[1],
                exact0_abs_pp=abs(signed[0]),
                exact1_abs_pp=abs(signed[1]),
                endpoint_abs_pp=endpoint,
                **dict(zip(SCORE_COLS, np.average(scores[:, j, :], axis=0, weights=nums))),
            )
        )
    assert summary[1]["observed"] == summary[2]["observed"]
    assert summary[0]["observed"] == n * d
    pd.DataFrame(details).to_csv(out / f"{split}_subclass.csv", index=False, float_format="%.16g")
    pd.DataFrame(summary).to_csv(out / f"{split}_endpoint.csv", index=False, float_format="%.16g")
    audit = {
        "split": split,
        "n_cells": n,
        "n_windows": d,
        "seconds": time.monotonic() - started,
        "input_bytes": [p.stat().st_size for p in paths],
        "same_axis": True,
        "same_subclass_row_order": True,
        "exact_mask_equality_B_C": True,
        "mask_digest_B_C_packed_block_order_sha256": mask_hash.hexdigest(),
        "matrix_order": KEYS,
        "archived_names": [p.name for p in paths],
    }
    (out / f"{split}_verified.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE", split, audit["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        default=PROJECT / "outputs/reports/simdnam_gaussian_benchmark/inputs.json",
    )
    p.add_argument("--out", type=Path, default=OUTPUTS / "icml_runs/matched_mask")
    p.add_argument("--block", type=int, default=8192)
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    args = p.parse_args()
    args.out = check_output(matrix_path(args.out))
    from evaluate.任务一.A1.metrics import column_wasserstein_1, endpoint_inflation_error
    from data.evaluation import natural_region_count

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    config = json.loads(args.inputs.read_text(encoding="utf-8"))
    validate_algorithm()
    protocol = {
        "split_order": args.splits,
        "models": NAMES,
        "inputs_sha256": sha(args.inputs),
        "script_sha256": sha(__file__),
        "A1_source_sha256": sha(PROJECT / "evaluate/任务一/A1/metrics.py"),
        "block_size": args.block,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "anndata": ad.__version__,
        },
        "scope": "Archived fixed outputs; no retraining; B copies C mask onto A, not a deployable model.",
        "global": "All observed entries, exact endpoints, signed candidate minus heldout in pp.",
        "common": "Within each subclass, at least one finite observation per window in all sources; equal valid-window weights within subclass, then real held-out subclass frequencies.",
        "native": "Pairwise finite-window eligibility for archived A1 reproduction check only.",
    }
    (args.out / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split in args.splits:
        if not (args.out / f"{split}_verified.json").is_file():
            run_split(split, config, args.out, args.block)
    for key in ["endpoint", "subclass"]:
        pd.concat(
            [pd.read_csv(args.out / f"{s}_{key}.csv") for s in args.splits], ignore_index=True
        ).to_csv(args.out / f"{key}.csv", index=False, float_format="%.16g")
    print("COMPLETE seconds", round(time.monotonic() - started, 2), flush=True)
