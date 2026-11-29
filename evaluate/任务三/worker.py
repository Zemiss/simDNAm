"""单进程调用现有训练和生成入口，供父进程采样资源。"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baseline.notebook import run_notebook_model
from data.paths import require_environment


NOTEBOOK_MODELS = {
    "Independent_ZOIB": "independent_zoib",
    "PCA_GMM": "pca_gmm",
    "Standard_VAE": "sample_standard_vae",
    "Standard_Latent_Diffusion": "train_and_sample_diffusion",
}
NEURAL = {"simscDNAm", "Standard_VAE", "Standard_Latent_Diffusion"}
METHODS = ("simscDNAm", "FittedMarginal", "Independent_ZOIB", "PCA_GMM",
           "simATAC", "simCAS", "Standard_VAE", "Standard_Latent_Diffusion")


def run(args):
    method, output = args.method, args.output
    training, target = args.inputs / "TrainingReal.h5ad", args.inputs / "HeldoutReal.h5ad"
    if method == "simscDNAm":
        import torch
        from model.src.config import TrainingConfig
        from model.src.pipeline import CASES, run_dataset

        torch.set_num_threads(args.threads)
        budget = (dict(VAE_PRETRAIN_EPOCHS=args.epoch_budget, DIFFUSION_WARMUP_EPOCHS=args.epoch_budget)
                  if args.epoch_budget is not None else {})
        config = TrainingConfig(SEED=args.seed, DDIM_SAMPLING_STEPS=50, **budget)
        cases = tuple(case for case in CASES if case[0] == "frozen_beta_1e6")
        if not cases:
            raise ValueError("找不到主实验入选候选 frozen_beta_1e6")
        run_dataset("run", training, target, output, config,
                    torch.device(args.device), cases=cases, exploratory=True)
        return output / "run/simscDNAm/data.h5ad"
    if method in NOTEBOOK_MODELS:
        settings = {"device": args.device} if method in NEURAL else {}
        if method in NEURAL and args.epoch_budget is not None:
            settings["max_epochs"] = args.epoch_budget
        return run_notebook_model(method, NOTEBOOK_MODELS[method], training, target, output, args.seed,
                                  threads=args.threads, **settings)

    from importlib import import_module
    baseline = import_module(f"baseline.{method}.inference")
    return baseline.run(training, target, output, seed=args.seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--epoch-budget", type=int)
    args = parser.parse_args()
    require_environment()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.threads])
    path = run(args)
    (args.output.parent / "generated.txt").write_text(str(path), encoding="utf-8")


if __name__ == "__main__":
    main()
