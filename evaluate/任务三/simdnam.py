"""独立测量 simDNAm 发布版权重在天然区域轴上的生成效率。"""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import anndata as ad
import numpy as np
import psutil
import torch

from data.evaluation import natural_region_count, validate_region_axis
from data.paths import OUTPUTS, PROJECT, check_output, require_environment


def generate(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    definition = PROJECT / "simDNAm/模型.ipynb"
    namespace = {"device": device, "seed": args.seed}
    for cell in json.loads(definition.read_text(encoding="utf-8"))["cells"]:
        if "simdnam-definition" in cell.get("metadata", {}).get("tags", []):
            exec(compile("".join(cell["source"]), str(definition), "exec"), namespace)

    start = time.perf_counter()
    with ExitStack() as stack:
        training, target = [ad.read_h5ad(path, backed="r") for path in (args.training, args.target)]
        for item in (training, target):
            stack.callback(item.file.close)
        v, d, factors = [torch.load(args.weights / name, map_location="cpu", weights_only=True) for name in
                        ("四状态VAE.pt", "DiT潜扩散.pt", "低秩载荷.pt")]
        if d.get("denoiser") != "DiT-adaLN-Zero":
            raise ValueError("需要发布版 DiT-adaLN-Zero 权重")
        validate_region_axis(training, target)
        count = training.n_vars
        if not count or natural_region_count(training.var_names) != count or v["n_regions"] != count:
            raise ValueError("训练、留出和检查点必须使用一致的天然区域轴")
        if not 0 < args.cells <= target.n_obs:
            raise ValueError("生成细胞数超出留出模板范围")
        rows = np.linspace(0, target.n_obs - 1, args.cells, dtype=int)
        obs, var = target.obs.iloc[rows].copy(), target.var.copy()
    labels = obs["Subclass"].astype(str).to_numpy()
    classes = np.array(v["classes"])
    if not np.isin(labels, classes).all():
        raise ValueError("生成模板包含训练时未见的亚类")
    ids = torch.as_tensor(np.searchsorted(classes, labels), device=device)
    width, tokens, block = v["width"], v["tokens"], v["block_width"]
    model = namespace["PerceiverZOIB"](count, len(classes), width, tokens, block).to(device)
    model.load_state_dict(v["state"])
    model.eval().requires_grad_(False)
    net = namespace["DiTTokenDenoiser"](width, tokens, len(classes), namespace["SinusoidalTimeEmbedding"](width)).to(device)
    net.load_state_dict(d["state"])
    net.eval().requires_grad_(False)
    center, scale = d["center"].to(device), d["scale"].to(device)
    schedule = torch.cumprod(1. - namespace["cosine_beta_schedule"](1000), dim=0).to(device)
    rank = factors["秩"]
    if factors["载荷"].shape != (count, rank):
        raise ValueError("Copula 载荷与发布检查点不匹配")
    loading = factors["载荷"].to(device)
    strength = json.loads((args.weights / "联合解码选模.json").read_text(encoding="utf-8"))["选中强度"]
    original_regions = v["n_regions"]
    del v, d, factors
    namespace.update(model=model, net=net, center=center, scale=scale, schedule=schedule, rank_size=rank,
                     n_regions=count)
    timings = {}
    draw = namespace["draw_latents"]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def timed_draw(conditions, rng_seed):
        before = time.perf_counter()
        latent = draw(conditions, rng_seed)
        sync()
        timings["潜采样秒"] = time.perf_counter() - before
        return latent

    namespace["draw_latents"] = timed_draw
    sync()
    ready = time.perf_counter()
    namespace["started"] = ready
    values = namespace["generate_joint"](ids, loading, strength)
    sync()
    decoded = time.perf_counter()
    if values.shape != (args.cells, count) or not np.isfinite(values).any(axis=1).all():
        raise ValueError("生成矩阵形状或有效观测不符合预期")
    obs["origin"], obs["generator"] = "Synthetic", "simDNAm"
    item = ad.AnnData(values, obs=obs, var=var)
    item.uns["生成"] = {"模型": "simDNAm", "去噪器": "DiT-adaLN-Zero", "采样": "DDIM", "DDIM步数": 50,
                      "Copula秩": rank, "Copula强度": strength, "随机种子": args.seed,
                      "源检查点区域数": original_regions}
    partial = args.output / "data.partial.h5ad"
    item.write_h5ad(partial, compression="lzf")
    partial.replace(args.output / "data.h5ad")
    finished = time.perf_counter()
    timings.update({"生成细胞数": args.cells, "区域数": count, "种子": args.seed, "设备": args.device,
                    "GPU": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "载入秒": ready - start, "解码秒": decoded - ready - timings["潜采样秒"],
                    "校验与写盘秒": finished - decoded, "端到端秒": finished - start,
                    "每秒生成细胞": args.cells / (finished - ready),
                    "峰值张量显存MiB": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                    "峰值保留显存MiB": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None})
    (args.output / "measurement.json").write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=OUTPUTS / "simDNAm/liu2023/natural")
    prepared = OUTPUTS / "min10-natural/preprocessing/liu2023/full"
    parser.add_argument("--training", type=Path, default=prepared / "TrainingReal.h5ad")
    parser.add_argument("--target", type=Path, default=prepared / "HeldoutReal.h5ad")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1169, 128, 512])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cells", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require_environment()
    args.output = check_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cells is not None:
        generate(args)
        return

    records = []
    for repeat in range(args.repeats):
        for size in args.sizes:
            run = args.output / f"{size}-{repeat + 1:02d}"
            run.mkdir()
            command = [sys.executable, __file__, "--output", str(run), "--cells", str(size),
                       "--weights", str(args.weights), "--training", str(args.training), "--target", str(args.target),
                       "--device", args.device, "--threads", str(args.threads), "--seed", str(args.seed + repeat)]
            with (run / "generation.log").open("wb") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                process = psutil.Process(child.pid)
                peak = 0
                while child.poll() is None:
                    try:
                        peak = max(peak, process.memory_info().rss)
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(0.1)
                if child.wait():
                    raise RuntimeError(f"生成失败，详见 {run / 'generation.log'}")
            record = json.loads((run / "measurement.json").read_text(encoding="utf-8"))
            record.update({"重复": repeat + 1, "峰值RSSMiB": peak / 2**20,
                           "H5AD大小字节": (run / "data.h5ad").stat().st_size})
            if (repeat, size) != (0, max(args.sizes)):
                (run / "data.h5ad").unlink()
            records.append(record)
            with (args.output / "runs.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=record)
                writer.writeheader()
                writer.writerows(records)
            print(size, repeat + 1, round(record["端到端秒"], 2), flush=True)


if __name__ == "__main__":
    main()
