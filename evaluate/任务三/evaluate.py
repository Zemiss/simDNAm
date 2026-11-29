"""实测共同规模输入的端到端耗时、主机内存和显存。"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import anndata as ad
import numpy as np
import pandas as pd
import psutil

from data.evaluation import dense_block, natural_region_count, read_labels, validate_region_axis
from data.paths import PROJECT, SERVER, check_output, require_environment
from evaluate.plotting import plot_color, plot_name, plt, save_figure
from evaluate.runtime import load_config
from evaluate.任务三.worker import METHODS, NEURAL, NOTEBOOK_MODELS


SCALES = (("base", 512, 128, 4000), ("more_cells", 1024, 256, 4000), ("more_regions", 512, 128, 8000))
FIELDS = ("耗时秒", "峰值RSS_MiB", "峰值显存_MiB", "每秒生成细胞")


def stratified_rows(labels, n, seed, minimum=1):
    """每类先保留最小配额，剩余按分层比例排列，规模之间保持嵌套。"""
    rng = np.random.default_rng(seed)
    fixed, extra, priorities = [], [], []
    for label in np.unique(labels):
        group = rng.permutation(np.flatnonzero(labels == label))
        fixed.extend(group[:minimum])
        rest = group[minimum:]
        extra.extend(rest)
        priorities.extend((np.arange(len(rest)) + 0.5) / len(rest) if len(rest) else [])
    if not len(fixed) <= n <= len(labels):
        raise ValueError("请求的细胞规模小于最小分层配额，或超过输入细胞数")
    chosen = np.argsort(priorities, kind="stable")[:n - len(fixed)]
    return np.sort(np.r_[fixed, np.asarray(extra, dtype=int)[chosen]])


def write_inputs(training, target, scale, folder, seed):
    _, train_size, target_size, total = scale
    folder.mkdir(parents=True, exist_ok=True)
    natural_count = natural_region_count(training.var_names)
    if not 0 < total <= natural_count:
        raise ValueError("规模的区域数不得超过天然区域数")
    columns = np.sort(np.random.default_rng(seed).permutation(natural_count)[:total])
    for source, count, minimum, name in ((training, train_size, 4, "TrainingReal"),
                                         (target, target_size, 1, "HeldoutReal")):
        path = folder / f"{name}.h5ad"
        if path.is_file():
            continue
        labels = read_labels(source, np.arange(source.n_obs))
        rows = stratified_rows(labels, count, seed, minimum)
        values = dense_block(source, rows, columns).astype(np.float32)
        partial = path.with_suffix(".partial.h5ad")
        ad.AnnData(values, obs=source.obs.iloc[rows].copy(), var=source.var.iloc[columns].copy()).write_h5ad(
            partial, compression="gzip", compression_opts=1)
        partial.replace(path)


def gpu_rss(pids, smi):
    result = subprocess.run([smi, "--query-compute-apps=pid,used_gpu_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    if result.returncode:
        return None
    values = [float(vram) for row in result.stdout.splitlines() if "," in row
              for pid, vram in [map(str.strip, row.split(",", 1))]
              if pid.isdigit() and int(pid) in pids and vram.isdigit()]
    return sum(values) if values else None


def profile(command, log_path, env, gpu, timeout):
    smi = shutil.which("nvidia-smi") if gpu else None
    rss_peak, gpu_peak = 0, None
    started = time.perf_counter()
    timed_out = False
    with log_path.open("wb") as log:
        child = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=(os.name == "posix"))
        pid = psutil.Process(child.pid)
        while child.poll() is None:
            rss, pids = 0, set()
            try:
                children = [pid, *pid.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for process in children:
                try:
                    rss += process.memory_info().rss
                    pids.add(process.pid)
                except psutil.NoSuchProcess:
                    continue
            rss_peak = max(rss_peak, rss)
            device_rss = gpu_rss(pids, smi) if smi else None
            if device_rss is not None:
                gpu_peak = max(gpu_peak or 0, device_rss)
            if time.perf_counter() - started > timeout:
                timed_out = True
                if os.name == "posix":
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    for process in reversed(children):
                        try:
                            process.kill()
                        except psutil.NoSuchProcess:
                            pass
                break
            try:
                child.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
        returncode = child.wait()
    return {"耗时秒": time.perf_counter() - started, "峰值RSS_MiB": rss_peak / 2 ** 20,
            "峰值显存_MiB": gpu_peak, "返回码": returncode, "状态": "超时" if timed_out else "失败"}


def validate_generated(path, target_path):
    with ExitStack() as stack:
        item, target = [ad.read_h5ad(name, backed="r") for name in (path, target_path)]
        for data in (item, target):
            stack.callback(data.file.close)
        validate_region_axis(target, item)
        left = item.obs["Subclass"].astype(str).value_counts().sort_index()
        right = target.obs["Subclass"].astype(str).value_counts().sort_index()
        pd.testing.assert_series_equal(left, right)


def write_report(records, output):
    table = pd.DataFrame(records)
    table.to_csv(output / "runs.csv", index=False)
    good = table[table["状态"] == "完成"]
    if good.empty:
        return
    keys = ["规模", "训练细胞数", "生成细胞数", "总区域数", "方法", "设备"]
    summary = good.groupby(keys, sort=False)[list(FIELDS)].agg(["count", "median", "min", "max"])
    summary.columns = [f"{key}_{statistic}" for key, statistic in summary.columns]
    summary.rename(columns={"耗时秒_count": "成功次数"}).reset_index().to_csv(output / "summary.csv", index=False)


def plot_results(output):
    file = output / "summary.csv"
    if not file.is_file():
        return
    summary = pd.read_csv(file)
    (output / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    keys = list(summary["规模"].unique())
    x = np.arange(len(keys))
    for method, group in summary.groupby("方法", sort=False):
        group = group.set_index("规模").reindex(keys)
        for axis, field, label in zip(axes, FIELDS[:3], ["Wall time (s)", "Peak host RSS (MiB)", "Peak GPU memory (MiB)"]):
            values = group[f"{field}_median"]
            if values.notna().any():
                axis.plot(x, values, marker="o", label=plot_name(method), color=plot_color(method))
            axis.set(xticks=x, xticklabels=[key.replace("_", " ").title() for key in keys], ylabel=label)
            axis.tick_params(axis="x", labelrotation=15)
    axes[0].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=len(labels),
               frameon=False, fontsize=9)
    save_figure(fig, output, "efficiency")


def main():
    parser = argparse.ArgumentParser(description="在同一批 Liu2023 分层子集上实测生成效率")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] /
                        ("config.server.yaml" if SERVER else "config.yaml"))
    parser.add_argument("--device", default="cuda:0", help="三个神经网络使用同一计算设备")
    parser.add_argument("--threads", type=int, default=8, help="每个运行的 CPU 线程预算")
    parser.add_argument("--repeats", type=int, default=2, help="每个方法和规模的独立次数")
    parser.add_argument("--epoch-budget", type=int, help="明确限制每个神经网络阶段的训练轮数，用作等预算效率实验")
    parser.add_argument("--timeout", type=int, default=7200, help="每次运行的最长秒数")
    args = parser.parse_args()
    if min(args.threads, args.repeats, args.timeout, args.epoch_budget or 1) < 1 or args.epoch_budget == 0:
        parser.error("线程、重复、超时和指定的轮数必须为正数")
    require_environment()
    cfg = load_config(args.config)
    resolve = lambda value: (args.config.resolve().parent / str(value)).resolve()
    base_output = check_output(resolve(cfg["output_dir"]))
    output = base_output / "efficiency" / (f"epoch_{args.epoch_budget}" if args.epoch_budget else "standard")
    output.mkdir(parents=True, exist_ok=True)
    source = [resolve(cfg[key]) for key in ("reference_h5ad", "real_h5ad")]
    smi = shutil.which("nvidia-smi")
    hardware = subprocess.run(
        [smi, "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False
    ).stdout.strip() if smi else None
    cpu = platform.processor()
    if not cpu and Path("/proc/cpuinfo").is_file():
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), "")
    implementation = ["model/src/pipeline.py", "model/src/training.py", "model/src/model.py",
                      "evaluate/任务三/evaluate.py", "evaluate/任务三/worker.py", "data/evaluation.py", "baseline/notebook.py",
                      *[f"baseline/{name}/model.ipynb" for name in NOTEBOOK_MODELS],
                      *[f"baseline/{name}/inference.py" for name in METHODS
                        if name != "simscDNAm" and name not in NOTEBOOK_MODELS]]
    metadata = {"种子": cfg["seed"], "规模": [list(scale) for scale in SCALES],
                "输入": [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in source],
                "轮数上限": args.epoch_budget, "神经设备": args.device,
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "线程": args.threads,
                "系统": platform.platform(), "CPU": cpu, "可见GPU": hardware,
                "Python": sys.executable, "源码SHA256": {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
                                                      for name in implementation}}
    manifest = output / "protocol.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        raise ValueError("效率实验目录已有不同输入、设备或源码的结果")
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    env = {**os.environ, **{key: str(args.threads) for key in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
           "PYTHONUNBUFFERED": "1"}
    records = []
    with ExitStack() as stack:
        training, target = [ad.read_h5ad(name, backed="r") for name in source[:2]]
        for data in (training, target):
            stack.callback(data.file.close)
        validate_region_axis(training, target)
        for scale in SCALES:
            name, train_size, target_size, regions = scale
            inputs = output / name / "inputs"
            write_inputs(training, target, scale, inputs, cfg["seed"])
            for repeat in range(1, args.repeats + 1):
                # 轮换顺序，避免某种方法总是冷启动。
                order = METHODS[repeat - 1:] + METHODS[:repeat - 1] if repeat <= len(METHODS) else METHODS
                for method in order:
                    dest = output / name / f"repeat_{repeat:02d}" / method
                    result_path = dest / "measurement.json"
                    previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
                    if previous.get("状态") == "完成" and Path(previous["产物"]).is_file():
                        records.append(previous)
                        continue
                    attempt = dest / f"attempt_{len(list(dest.glob('attempt_*'))) + 1:02d}"
                    attempt.mkdir(parents=True)
                    linked = attempt / "inputs"
                    linked.mkdir()
                    for path in inputs.iterdir():
                        os.link(path, linked / path.name)
                    device = args.device if method in NEURAL else "cpu"
                    command = [sys.executable, str(Path(__file__).with_name("worker.py")), method, str(linked),
                               str(attempt / "generated"), "--seed", str(cfg["seed"] + repeat - 1),
                               "--threads", str(args.threads), "--device", device]
                    if args.epoch_budget is not None:
                        command.extend(["--epoch-budget", str(args.epoch_budget)])
                    log = attempt / "worker.log"
                    measurement = profile(command, log, env, device.startswith("cuda"), args.timeout)
                    result = {"规模": name, "方法": method, "重复": repeat, "设备": device,
                              "训练细胞数": train_size, "生成细胞数": target_size, "总区域数": regions,
                              "日志": str(log), "产物": None, "每秒生成细胞": None, **measurement}
                    if measurement["返回码"] == 0:
                        try:
                            path = Path((attempt / "generated.txt").read_text(encoding="utf-8"))
                            validate_generated(path, linked / "HeldoutReal.h5ad")
                            result.update({"状态": "完成", "产物": str(path),
                                           "每秒生成细胞": target_size / measurement["耗时秒"]})
                        except (OSError, ValueError, AssertionError) as error:
                            result["错误"] = str(error)
                    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                    records.append(result)
                    write_report(records, output)
                    print(name, repeat, method, result["状态"], round(result["耗时秒"], 2), flush=True)
    write_report(records, output)
    plot_results(output)
    if any(record["状态"] != "完成" for record in records):
        raise SystemExit("部分方法未完成，详见 runs.csv 及独立日志")


if __name__ == "__main__":
    main()
