"""项目路径、服务器输出约束与运行环境检查。"""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
SERVER = PROJECT == (Path.home() / 'program/xb/simscDNAm').resolve()
DATA_ROOT = Path.home() / 'data/xb/simscDNAm' if SERVER else PROJECT / 'data/raw'
OUTPUTS = Path.home() / 'data/xb/outputs/simscDNAm' if SERVER else PROJECT / 'outputs'


def matrix_path(value):
    """解析论文输入清单中的矩阵路径，服务器使用独立的输出根目录。"""
    path = Path(value).expanduser()
    if path.is_relative_to('outputs'):
        return OUTPUTS / path.relative_to('outputs')
    return PROJECT / path


def check_output(path):
    path = Path(path).expanduser().resolve()
    if SERVER:
        path.relative_to(OUTPUTS.resolve())
    return path


def require_environment():
    if Path(sys.prefix).name.lower() != 'simscdnam':
        raise RuntimeError(f'请使用 simscDNAm Python 环境，当前为 {sys.executable}')
