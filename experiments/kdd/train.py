"""复用原始训练与解码定义。每个规模使用独立进程。"""
import resource, torch
from data.training import internal_subclass_split
from experiments.grouped_zoib_copula.archived_components import fit_copula
for cell in json.loads(source('simDNAm/模型.ipynb'))['cells']:
    if 'simdnam-definition' in cell.get('metadata',{}).get('tags',[]):
        exec(''.join(cell['source']))
definitions('训练', ['cache_training','initialize_parameters','fit_vae','posterior_mean','conditional_residuals'])
definitions('条件高斯生成',['fit_moments','draw_gaussian','decode_gaussian'])
device=torch.device('cuda:0')
torch.set_num_threads(8)
mode, seed, n_regions = args[0], int(args[1]), int(args[2])
torch.manual_seed(seed)
rng=np.random.default_rng(seed)
generator=torch.Generator(device=device).manual_seed(seed)
posterior_generator=torch.Generator(device=device).manual_seed(seed+1)
output=K/f'{mode}_{seed}_{n_regions}'
if output.exists() and any(output.iterdir()):
    raise FileExistsError(f'请为重新计时使用空目录，避免覆盖已有结果 {output}')
output.mkdir(exist_ok=True)
base=O/'simDNAm/ablation/liu2023/natural/v1-diagnostic-20261215/C'
prepared=resolve(inputs['training']['Liu2023-cell']).parent
train=ad.read_h5ad(prepared/'TrainingReal.h5ad',backed='r')
held=ad.read_h5ad(prepared/'HeldoutReal.h5ad',backed='r')
assert train.var_names.equals(held.var_names) and not len(train.obs_names.intersection(held.obs_names))
audit=pd.read_csv(base/'work/input_cell_audit.csv',keep_default_na=False,dtype={'cell_id':str})
labels=audit.Subclass.to_numpy()
assert np.array_equal(audit.cell_id,train.obs_names) and np.array_equal(labels,train.obs.Subclass.astype(str))
fit,val=internal_subclass_split(np.flatnonzero(audit.retained),labels,.1,42)
rows=np.r_[fit,val]
n_fit=len(fit)
classes=np.unique(labels[rows])
class_id=torch.as_tensor(np.searchsorted(classes,labels[rows]),device=device)
ids=torch.as_tensor(pd.Index(classes).get_indexer(held.obs.Subclass.astype(str)),device=device)
assert (ids>=0).all()
training=np.load(base/'work/values.float32.npy',mmap_mode='r')[:,:n_regions].copy()
for i in np.linspace(0,len(training)-1,12,dtype=int):
    np.testing.assert_array_equal(training[i],train.X[i,:n_regions])
axis=output/'axis.h5ad'
ad.AnnData(var=train.var.iloc[:n_regions].copy()).write_h5ad(axis)
train.file.close()
held.file.close()
use_latent=True
width,token_count=64,8
vae_file=output/'四状态VAE.pt'
records=[]
def tick():
    torch.cuda.synchronize()
    return time.perf_counter()
def measured(name,start,rank=32):
    records.append(dict(stage=name,mode=mode,train_seed=seed,M=n_regions,rank=rank,seconds=tick()-start,
        peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,peak_rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        device=torch.cuda.get_device_name(),nfit=n_fit,nval=len(val),ngen=len(ids)))
    pd.DataFrame(records).to_csv(output/'time.csv',index=False)
    print(records[-1])
started=tick()
model=PerceiverZOIB(n_regions,len(classes),width,token_count).to(device)
if mode=='stat':
    data,states=cache_training()
    initialize_parameters()
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias.zero_()
    del data,states
else:
    if mode=='rank':
        vae_file=base/'四状态VAE.pt'
    else:
        data,states=cache_training()
        fit_vae()
        del data,states
    ck=torch.load(vae_file,map_location='cpu',weights_only=True)
    assert ck['classes']==classes.tolist()
    model.load_state_dict(ck['state'])
    del ck
model.eval().requires_grad_(False)
moments=fit_moments(model,classes,training,audit,fit) if mode!='stat' else None
measured('decoder_prior',started)
start=tick()
mu,cids=posterior_mean(fit)
if mode=='stat':
    mu=torch.zeros_like(mu)
res=conditional_residuals(mu,cids)
measured('residuals',start)
for rank in ([8,16,32,64,128] if mode=='rank' else [32]):
    torch.cuda.reset_peak_memory_stats()
    start=tick()
    dest=output/f'r{rank}.pt'
    fit_copula(lambda:res,axis,dest,device,rank,seed)
    (output/'训练似然.csv').replace(output/f'fit{rank}.csv')
    measured('copula_fit',start,rank)
    weights_rank=torch.load(dest,map_location=device,weights_only=True)
    arms=['Refined']
    if rank==32 and mode!='scale':
        arms+=['Independent','SVD']
        if mode!='stat':
            arms+=['Interior']
    for arm in arms:
        target=output/f'{arm}{rank}.npy'
        start=tick()
        z=draw_gaussian(ids,moments,(8,64),42) if moments else torch.zeros((len(ids),8,64),device=device)
        load=weights_rank['初始' if arm=='SVD' else '载荷']
        name={'Independent':'关闭Copula','Interior':'移除端点质量'}.get(arm,'Gaussian')
        matrix=decode_gaussian(z,ids,load,1.5,name,42)
        measured(arm,start,rank)
        assert np.isfinite(matrix).any(1).all() and np.nanmin(matrix)>=0 and np.nanmax(matrix)<=1
        np.save(output/'partial.npy',matrix)
        (output/'partial.npy').replace(target)
        del matrix
    del weights_rank,load
print('DONE')
