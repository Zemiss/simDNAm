"""测量发布版权重的潜采样、解码效率与距离分层共甲基化误差。"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch

from data.evaluation import natural_region_count, validate_region_axis
from data.paths import OUTPUTS, PROJECT, check_output, require_environment
from evaluate.任务一.A2.genomic_distance import DISTANCE_ERROR_COLUMN, MIN_CELLS, genomic_distance_error


VARIANTS = (("gaussian", 0), ("ddim", 10), ("ddim", 25), ("ddim", 50), ("ddim_independent", 50))
SEEDS = (42, 43, 44)
NATURAL_COUNT = 272544
SELECTION_SEED = 20261129


def select_template(training, heldout):
    counts = training.obs["Subclass"].astype(str).value_counts()
    labels = heldout.obs["Subclass"].astype(str).to_numpy()
    ranked = sorted(counts.index, key=lambda name: (-counts[name], name))
    quotas = (171, 171, 170)
    classes = [name for name in ranked if (labels == name).sum() >= max(quotas)][:len(quotas)]
    if len(classes) != len(quotas) or min(quotas) < MIN_CELLS:
        raise ValueError("真实留出的高频亚类配额不足")
    rng = np.random.default_rng(SELECTION_SEED)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == name), quota, replace=False)
                                   for name, quota in zip(classes, quotas)]))


@torch.inference_mode()
def draw_latents(ids, seed, steps, *, device, center, scale, schedule, net):
    rng = torch.Generator(device=device).manual_seed(seed)
    times = torch.linspace(len(schedule) - 1, 0, steps, device=device, dtype=torch.long)
    latents = []
    for condition in ids.split(24):
        latent = torch.randn((len(condition), *center.shape), device=device, generator=rng)
        clean = latent
        for i, step in enumerate(times):
            a = schedule[step]
            prediction = net(latent, step.expand(len(condition)), condition)
            clean = a.sqrt() * latent - (1. - a).sqrt() * prediction
            if i + 1 < len(times):
                noise = (1. - a).sqrt() * latent + a.sqrt() * prediction
                next_a = schedule[times[i + 1]]
                latent = next_a.sqrt() * clean + (1. - next_a).sqrt() * noise
        latents.append(clean * scale + center)
    return torch.cat(latents)


def generate(output, prepared, weights, definition, device, rows, sampler, steps, repeat, seed):
    namespace = {"device": device, "seed": seed}
    for cell in json.loads(definition.read_text(encoding="utf-8"))["cells"]:
        if "simdnam-definition" in cell.get("metadata", {}).get("tags", []):
            exec(compile("".join(cell["source"]), str(definition), "exec"), namespace)
    start = time.perf_counter()
    with ExitStack() as stack:
        training = ad.read_h5ad(prepared / "TrainingReal.h5ad", backed="r")
        stack.callback(training.file.close)
        target = ad.read_h5ad(prepared / "HeldoutReal.h5ad", backed="r")
        stack.callback(target.file.close)
        validate_region_axis(training, target)
        obs, var = target.obs.iloc[rows].copy(), target.var.copy()
        count = natural_region_count(training.var_names)
        if count != NATURAL_COUNT or count != training.n_vars:
            raise ValueError("应使用 272,544 个天然区域")
        vae, dit, factors = (torch.load(weights / name, map_location="cpu", weights_only=True)
                             for name in ("四状态VAE.pt", "DiT潜扩散.pt", "低秩载荷.pt"))
    if dit.get("denoiser") != "DiT-adaLN-Zero" or vae["n_regions"] != count:
        raise ValueError("检查点与发布版不一致")
    classes = np.asarray(vae["classes"])
    labels = obs["Subclass"].astype(str).to_numpy()
    if not np.isin(labels, classes).all():
        raise ValueError("留出模板包含未知亚类")
    ids = torch.as_tensor(np.searchsorted(classes, labels), device=device)
    width, tokens, block = vae["width"], vae["tokens"], vae["block_width"]
    model = namespace["PerceiverZOIB"](count, len(classes), width, tokens, block).to(device)
    model.load_state_dict(vae["state"])
    model.eval().requires_grad_(False)
    net = namespace["DiTTokenDenoiser"](width, tokens, len(classes), namespace["SinusoidalTimeEmbedding"](width)).to(device)
    net.load_state_dict(dit["state"])
    net.eval().requires_grad_(False)
    center, scale = dit["center"].to(device), dit["scale"].to(device)
    schedule = torch.cumprod(1. - namespace["cosine_beta_schedule"](1000), dim=0).to(device)
    rank, loading = factors["秩"], factors["载荷"].to(device)
    strength = float(json.loads((weights / "联合解码选模.json").read_text(encoding="utf-8"))["选中强度"])
    if rank != 32 or strength != 1.5 or loading.shape != (count, rank):
        raise ValueError("Copula 参数与发布版不一致")
    del vae, dit, factors
    namespace.update(model=model, net=net, center=center, scale=scale, schedule=schedule, rank_size=rank, n_regions=count)
    released_draw = namespace["draw_latents"]
    latent_seconds = None

    def timed_draw(conditions, rng_seed):
        nonlocal latent_seconds
        before = time.perf_counter()
        if steps == 50:
            latent = released_draw(conditions, rng_seed)
        else:
            latent = draw_latents(conditions, rng_seed, steps, device=device, center=center,
                                  scale=scale, schedule=schedule, net=net)
        torch.cuda.synchronize(device)
        latent_seconds = time.perf_counter() - before
        return latent

    def independent_x(params, _factor_noise, local_noise, mask_noise, _load, _strength, pool):
        probability = torch.special.ndtr(local_noise).cpu().numpy()
        result = np.empty_like(probability)
        groups = np.array_split(np.arange(len(probability)), 8)
        inverse_zoib = namespace["inverse_zoib"]
        tasks = [pool.submit(inverse_zoib, probability[i], *params[i, :, 1:].transpose(2, 0, 1)) for i in groups]
        for indices, task in zip(groups, tasks):
            result[indices] = task.result()
        result[mask_noise < params[..., 0]] = np.nan
        return result

    namespace["draw_latents"] = timed_draw
    if sampler == "ddim_independent":
        namespace["copula_x"] = independent_x
    torch.cuda.synchronize(device)
    ready = time.perf_counter()
    namespace["started"] = ready
    values = namespace["generate_joint"](ids, loading, strength)
    torch.cuda.synchronize(device)
    decoded = time.perf_counter()
    if values.shape != (len(rows), count) or not np.isfinite(values).any(axis=1).all():
        raise ValueError("生成矩阵形状或观测值不符合预期")
    obs["origin"], obs["generator"] = "Synthetic", sampler
    item = ad.AnnData(values, obs=obs, var=var)
    item.uns["生成"] = {"采样": sampler, "DDIM步数": steps, "随机种子": seed,
                      "Copula强度": 0. if sampler == "ddim_independent" else strength}
    filename = f"{sampler}_{steps}_{seed}.h5ad"
    partial = output / f"{filename}.partial"
    item.write_h5ad(partial, compression="lzf")
    partial.replace(output / filename)
    finished = time.perf_counter()
    namespace.clear()
    return dict(sampler=sampler, steps=steps, repeat=repeat, seed=seed, seconds=finished - start,
                latent_seconds=latent_seconds, decode_seconds=decoded - ready - latent_seconds,
                load_seconds=ready - start, validate_write_seconds=finished - decoded,
                cells=len(rows), regions=count, h5ad=filename)


def compare(output, records, prepared, rows, excluded):
    print("开始距离分层共甲基化评分", flush=True)
    with ExitStack() as stack:
        training = ad.read_h5ad(prepared / "TrainingReal.h5ad")
        heldout = ad.read_h5ad(prepared / "HeldoutReal.h5ad", backed="r")
        stack.callback(heldout.file.close)
        datasets = {"训练参照": training, "真实数据": heldout}
        indices = {"训练参照": np.arange(training.n_obs), "真实数据": rows}
        methods = [record["h5ad"] for record in records]
        for name in methods:
            item = ad.read_h5ad(output / name, backed="r")
            stack.callback(item.file.close)
            if not item.obs_names.equals(heldout.obs_names[rows]):
                raise ValueError("生成矩阵与固定留出模板行序不一致")
            datasets[name] = item
            indices[name] = np.arange(len(rows))
        summary, protocol = genomic_distance_error(datasets, indices, methods, NATURAL_COUNT, seed=42,
                                                   excluded_pairs_csv=excluded)
    errors = summary.set_index("方法")[DISTANCE_ERROR_COLUMN]
    if len(protocol["有效亚类"]) != 3 or not np.isfinite(errors).all():
        raise ValueError(f"距离分层共甲基化评分缺失: {protocol['未评分亚类']}")
    for record in records:
        record["error"] = errors[record["h5ad"]]
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_environment()
    output = check_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    prepared = OUTPUTS / "min10-natural/preprocessing/liu2023/full"
    weights = OUTPUTS / "simDNAm/liu2023/natural"
    definition = PROJECT / "simDNAm/模型.ipynb"
    excluded = PROJECT / "simDNAm/内部固定区域对.csv"
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    with ExitStack() as stack:
        training = ad.read_h5ad(prepared / "TrainingReal.h5ad", backed="r")
        stack.callback(training.file.close)
        heldout = ad.read_h5ad(prepared / "HeldoutReal.h5ad", backed="r")
        stack.callback(heldout.file.close)
        rows = select_template(training, heldout)
        quota = heldout.obs["Subclass"].iloc[rows].astype(str).value_counts().to_dict()
        names = heldout.obs_names[rows].tolist()
    print(f"GPU: {torch.cuda.get_device_name(device)}；固定留出配额: {quota}", flush=True)

    progress = output / "tradeoff_progress.csv"
    records = pd.read_csv(progress).to_dict("records") if progress.exists() else []
    completed = {(r["sampler"], r["steps"], r["seed"]) for r in records}
    for repeat, seed in enumerate(SEEDS, 1):
        offset = 2 * (repeat - 1) % len(VARIANTS)
        for sampler, steps in VARIANTS[offset:] + VARIANTS[:offset]:
            if (sampler, steps, seed) not in completed:
                print(f"生成 {sampler} {steps}，种子 {seed}", flush=True)
                record = generate(output, prepared, weights, definition, device, rows, sampler, steps, repeat, seed)
                records.append(record)
                partial = progress.with_suffix(".partial")
                pd.DataFrame(records).to_csv(partial, index=False)
                partial.replace(progress)
                print(f"完成 {sampler} {steps}，种子 {seed}，{record['seconds']:.2f} s", flush=True)
    a2 = compare(output, records, prepared, rows, excluded)
    protocol = {"权重目录": str(weights), "输入目录": str(prepared), "测量目录": str(output),
                "天然区域数": NATURAL_COUNT, "生成种子": SEEDS, "生成细胞数": len(rows),
                "亚类配额": quota, "配额规则": "按训练频次选取可满足配额的三个亚类，在留出集内无放回随机抽取",
                "模板抽样种子": SELECTION_SEED, "模板留出行号": rows.tolist(), "模板留出细胞": names,
                "变体": VARIANTS, "运行顺序": "每种子循环移位两位，单进程顺序执行，各变体重新载入发布权重",
                "随机数": "每个种子各变体共享初始高斯块的分块和随机流，并共享局部解码噪声及缺失随机流",
                "定标高斯": "使用发布 DiT 的逐 token 均值及标准差校准独立高斯抽样，保留条件解码和 Copula",
                "独立解码": "保持 50 步 DDIM 和四状态条件解码，共用局部及缺失噪声，跳过 Copula 矩阵乘法及归一化",
                "端到端定义": "输入及权重载入起至 LZF 压缩 H5AD 写出并重命名止，包含生成校验，评估另计",
                "各段定义": "潜采样与解码完成后同步 CUDA，解码含 CPU 逆分布采样和输出数组构建",
                "误差定义": "距离分层共甲基化误差，按三个亚类等权平均，每亚类取五个相对 5–10 Mb 锚点的有符号 Pearson 曲线误差的平均绝对值",
                "评分区域对": "所有变体、所有种子及真实对照共用有效区域对，真实留出按固定模板子集评分",
                "共甲基化评分种子": 42, "距离分层共甲基化": a2, "GPU": torch.cuda.get_device_name(device),
                "CUDA_VISIBLE_DEVICES": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "CPU线程设置": 8,
                "PyTorch": str(torch.__version__),
                "源码SHA256": {str(path.name): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (Path(__file__), definition, excluded,
                                            PROJECT / "evaluate/任务一/A2/genomic_distance.py")}}
    pd.DataFrame(records).to_csv(output / "tradeoff_runs.csv", index=False)
    (output / "tradeoff_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
