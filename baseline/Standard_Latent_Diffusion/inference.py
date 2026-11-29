"""Standard Latent Diffusion 的命令行入口。"""
from baseline.notebook import run_model


if __name__ == '__main__':
    run_model('Standard_Latent_Diffusion', 'train_and_sample_diffusion', neural=True)
