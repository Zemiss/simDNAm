import math

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch import nn
from numpy.polynomial.legendre import leggauss

nodes, weights = leggauss(12)


def independent_zoib(train, labels, targets, seed=42):
    rng = np.random.default_rng(seed)
    result = np.empty((len(targets), train.shape[1]), dtype=np.float32)
    for label in np.unique(targets):
        positions = np.flatnonzero(targets == label)
        sources = np.flatnonzero(labels == label)
        for start in range(0, train.shape[1], 2048):
            columns = slice(start, start + 2048)
            x = train[sources, columns].astype(np.float64)
            interior = (x > 0) & (x < 1)
            counts = interior.sum(axis=0)
            denom = np.maximum(counts, 1)
            mean = np.where(interior, x, 0).sum(axis=0) / denom
            variance = np.where(interior, (x - mean) ** 2, 0).sum(axis=0) / denom
            concentration = mean * (1 - mean) / np.maximum(variance, 1e-12) - 1
            usable = (counts >= 2) & (variance > 1e-12) & (concentration > 0)
            shape_a = np.where(usable, mean * concentration, 1)
            shape_b = np.where(usable, (1 - mean) * concentration, 1)
            size = (len(positions), x.shape[1])
            bulk = np.where(usable, rng.beta(shape_a, shape_b, size=size), mean)
            u = rng.random(size)
            zero = (x == 0).mean(axis=0)
            one = (x == 1).mean(axis=0)
            result[positions, columns] = np.where(u < zero, 0, np.where(u >= 1 - one, 1, bulk))
    return result


def bivar_low_tail(a, b, rho):
    q = torch.as_tensor(nodes, dtype=a.dtype, device=a.device)
    w = torch.as_tensor(weights, dtype=a.dtype, device=a.device)
    r = 0.5 * rho.unsqueeze(-1) * (q + 1)
    var = 1.0 - r.square()
    a2, b2 = a.unsqueeze(-1), b.unsqueeze(-1)
    numer = a2.square() + b2.square() - 2 * r * a2 * b2
    integrand = (-0.5 * numer / var).exp() / var.sqrt()
    delta = 0.5 * rho * (integrand * w).sum(-1) / (2 * math.pi)
    return torch.special.ndtr(a) * torch.special.ndtr(b) + delta


def mixed_pair_log_ratio(z1, z2, s1, s2, rho):
    # 1 等于 Y=0，2 等于 Y=1，3 为区间内连续观测。缺失在调用前筛除。
    rho = rho.clamp(-0.97, 0.97)
    cont1, cont2 = s1 == 3, s2 == 3
    result = torch.empty_like(z1)
    both = cont1 & cont2
    x, y, r = z1[both], z2[both], rho[both]
    var = 1.0 - r.square()
    result[both] = -0.5 * var.log() + (2 * r * x * y - r.square() * (x.square() + y.square())) / (
        2 * var
    )
    one = cont1 ^ cont2
    c = torch.where(cont1[one], z1[one], z2[one])
    d = torch.where(cont1[one], z2[one], z1[one])
    sign = torch.where(torch.where(cont1[one], s2[one], s1[one]) == 1, 1.0, -1.0)
    r = rho[one]
    result[one] = torch.special.log_ndtr(
        sign * (d - r * c) / (1.0 - r.square()).sqrt()
    ) - torch.special.log_ndtr(sign * d)
    neither = ~(cont1 | cont2)
    sign1 = torch.where(s1[neither] == 1, 1.0, -1.0)
    sign2 = torch.where(s2[neither] == 1, 1.0, -1.0)
    x, y = z1[neither] * sign1, z2[neither] * sign2
    p = bivar_low_tail(x, y, (rho[neither] * sign1 * sign2)).clamp_min(1e-12)
    result[neither] = p.log() - torch.special.log_ndtr(x) - torch.special.log_ndtr(y)
    return result


def initialize_loadings(residual, rank, rng):
    device, n_regions = residual.device, residual.shape[1]
    projection = rank + 8

    # 使用分块乘法和正交基，避免构建全区域相关矩阵。
    def left(w):
        ans = torch.zeros((len(residual), w.shape[-1]), device=device)
        for i in range(0, n_regions, 8192):
            j = min(i + 8192, n_regions)
            ans += residual[:, i:j].float() @ w[i:j]
        return ans

    def right(q):
        return torch.cat(
            [residual[:, i : i + 8192].float().T @ q for i in range(0, n_regions, 8192)]
        )

    base = torch.randn((n_regions, projection), device=device, generator=rng)
    basis = torch.linalg.qr(left(base)).Q
    for _ in range(2):
        basis = torch.linalg.qr(left(right(basis))).Q
    t = right(basis)
    spectrum, vector = torch.linalg.eigh(t.T @ t)
    principal = basis @ vector[:, -rank:]
    load = right(principal) / math.sqrt(len(residual) - 1)
    norm = load.norm(dim=1, keepdim=True)
    unit = load / torch.maximum(torch.ones_like(norm), norm / 0.8)
    return unit / (1.0 - unit.square().sum(1, keepdim=True)).sqrt()


def distance_candidates(features, device):
    values = [(str(name).rsplit("_", 2)[0], int(str(name).rsplit("_", 2)[1])) for name in features]
    by_coordinate = {c: i for i, c in enumerate(values)}
    return [
        torch.as_tensor(
            [
                (i, by_coordinate[(chr, start + distance)])
                for i, (chr, start) in enumerate(values)
                if (chr, start + distance) in by_coordinate
            ],
            device=device,
        )
        for distance in (10_000, 100_000, 1_000_000)
    ]


def fit_copula(zoib_residuals, trainfile, weights_file, device, rank_size, seed):
    rng = torch.Generator(device=device).manual_seed(seed + 72)
    edges, codes, residual = zoib_residuals()
    n_cells, n_regions = edges.shape
    initial = initialize_loadings(residual, rank_size, rng)
    del residual
    feature_meta = ad.read_h5ad(trainfile, backed="r")
    try:
        names = feature_meta.var_names.to_numpy(copy=True)
    finally:
        feature_meta.file.close()
    nearby = distance_candidates(names, device)
    raw = nn.Parameter(initial.clone())
    opt = torch.optim.Adam([raw], lr=0.0015, fused=True)
    history = []
    for step in range(1, 481):
        selected = torch.randint(n_cells, (72,), device=device, generator=rng)
        random_pairs = torch.randint(n_regions, (600, 2), device=device, generator=rng)
        close = [
            bank[torch.randint(len(bank), (312,), device=device, generator=rng)] for bank in nearby
        ]
        pairs = torch.cat([random_pairs, *close])
        left, right = pairs.unbind(-1)
        t1 = codes[selected[:, None], left[None, :]]
        t2 = codes[selected[:, None], right[None, :]]
        valid = (t1 > 0) & (t2 > 0) & (left != right)[None, :]
        q1 = edges[selected[:, None], left[None, :]].float()
        q2 = edges[selected[:, None], right[None, :]].float()
        w1, w2 = raw[left], raw[right]
        weight1 = w1 / (1.0 + w1.square().sum(-1, keepdim=True)).sqrt()
        weight2 = w2 / (1.0 + w2.square().sum(-1, keepdim=True)).sqrt()
        rho = (weight1 * weight2).sum(-1).expand_as(q1)
        loggain = mixed_pair_log_ratio(q1[valid], q2[valid], t1[valid], t2[valid], rho[valid])
        anchor = (w1 - initial[left]).square().mean() + (w2 - initial[right]).square().mean()
        loss = -loggain.mean() + 0.08 * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % 40 == 0:
            record = {
                "步": step,
                "负成对对数似然增量": float(-loggain.mean().detach()),
                "正则": float(anchor.detach()),
            }
            print("混合型成对似然", record, flush=True)
            history.append(record)
    pd.DataFrame(history).to_csv(weights_file.parent / "训练似然.csv", index=False, encoding="utf-8-sig")
    assert torch.isfinite(raw).all()
    part = weights_file.with_suffix(".partial.pt")
    torch.save({"初始": initial.cpu(), "载荷": raw.detach().cpu(), "秩": rank_size}, part)
    part.replace(weights_file)
