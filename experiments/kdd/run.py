"""在项目根目录运行。源码包模式只读取上传的快照，所有输出独立存放。"""
from pathlib import Path
import os, sys, json, zipfile, ast, time
import numpy as np
import pandas as pd
import anndata as ad

archive = os.environ.get('KDD_SOURCE')
sys.path.insert(0, archive or str(Path.cwd()))
def source(name):
    if archive:
        with zipfile.ZipFile(archive) as z:
            return z.read(name).decode('utf-8-sig')
    return Path(name).read_text(encoding='utf-8-sig')

server=Path.cwd().resolve()==(Path.home()/'program/xb/simscDNAm').resolve()
server_output=Path.home()/'data/xb/outputs/simscDNAm'
O=Path(os.environ.get('KDD_ROOT',server_output if server else 'outputs')).resolve()
if server:
    O.relative_to(server_output.resolve())
K = O / os.environ.get('KDD_RUN', 'kdd27_dec19')
K.resolve().relative_to(O)
K.mkdir(exist_ok=True, parents=True)
inputs = json.loads(source('outputs/reports/simdnam_gaussian_benchmark/inputs.json'))
def resolve(name):
    return O / Path(name).relative_to('outputs')

def definitions(name, names):
    cells = json.loads(source('simDNAm/'+name+'.ipynb'))['cells']
    code = '\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code')
    if stage=='counts' and name=='训练':
        code=code.replace('rng.choice(n_regions,2560,replace=False)','rng.choice(n_regions,n_regions,replace=False)')
    tree = ast.parse(code)
    tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert {x.name for x in tree.body} == set(names)
    exec(compile(tree,name,'exec'),globals())

stage, *args = sys.argv[1:]
assert stage in ('train','score','power','counts','regional')
exec(compile(source(f'experiments/kdd/{stage}.py'),stage,'exec'))