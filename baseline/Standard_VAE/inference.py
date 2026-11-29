"""Standard VAE 的命令行入口。"""
from baseline.notebook import run_model


if __name__ == '__main__':
    run_model('Standard_VAE', 'sample_standard_vae', neural=True)
