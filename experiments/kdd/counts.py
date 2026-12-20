"""独立 mCG 基因面板。以真实覆盖生成的 Beta-binomial 检查 H1 的适用范围。"""
import h5py, hashlib, warnings
from scipy.stats import wasserstein_distance
from data.training import internal_subclass_split
from evaluate.任务一.A1.metrics import column_wasserstein_1,endpoint_inflation_error
for cell in json.loads(source('simDNAm/模型.ipynb'))['cells']:
    if 'simdnam-definition' in cell.get('metadata',{}).get('tags',[]):
        exec(''.join(cell['source']))
definitions('训练',['cache_training','initialize_parameters','fit_vae','posterior_mean','conditional_residuals','initialize_loadings'])
definitions('条件高斯生成',['fit_moments','draw_gaussian','decode_gaussian'])
path=Path(os.environ.get('KDD_COUNTS',Path.home()/'data/xb/simscDNAm/Liu2021_methylVI/Liu2021_batch.h5mu'))
with h5py.File(path) as f:
    g=f['mod/mCG']
    cov,mc=g['layers/cov'][:],g['layers/mc'][:]
    assert cov.shape==mc.shape==(10726,2500) and (mc<=cov).all()
    def annotation(key):
        col=g['obs'][key]
        assert col['codes'][:].min()>=0
        return col['categories'].asstr()[:][col['codes'][:]]
    labels=annotation('CoarseType')
    group=np.char.add(np.asarray(labels,str),np.asarray(annotation('Protocol'),str))
    ids0=g['obs'][g['obs'].attrs['_index']][:]
    assert len(set(ids0))==len(labels)
training=np.divide(mc,cov,out=np.full(mc.shape,np.nan,dtype='f'),where=cov>0)
outer,test=internal_subclass_split(np.arange(len(labels)),group,.20,2027)
fit,val=internal_subclass_split(outer,labels,.10,42)
assert not set(ids0[outer])&set(ids0[test])
rows=np.r_[fit,val]
n_fit,n_regions=len(fit),training.shape[1]
device=torch.device('cuda:0')
torch.set_num_threads(6)
use_latent=True
width,token_count=64,8
seed=int(args[0])
output=K/f'counts_{seed}'
output.mkdir(exist_ok=True)
vae_file=output/'四状态VAE.pt'
classes=np.unique(labels[fit])
audit=pd.DataFrame({'Subclass':labels})
class_id=torch.as_tensor(np.searchsorted(classes,labels[rows]),device=device)
ids=torch.as_tensor(pd.Index(classes).get_indexer(labels[test]),device=device)
assert (ids>=0).all()
gen=np.random.default_rng(42)
bb=np.full_like(training[test],np.nan)
for c in classes:
    train_idx=fit[labels[fit]==c]
    target=labels[test]==c
    trial=cov[gen.choice(train_idx,target.sum())]
    x=training[train_idx].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        p=np.nanmean(x,axis=0)
        v=np.nanvar(x,axis=0,ddof=1)
        inv=np.nanmean(1/np.where(cov[train_idx]>0,cov[train_idx],np.nan),axis=0)
    good=(p>0)&(p<1)&np.isfinite(v)&(inv<1)
    rho=np.zeros_like(p)
    rho[good]=np.clip((v[good]/(p[good]*(1-p[good]))-inv[good])/(1-inv[good]),0,.9999)
    mix=rho>0
    prob=np.broadcast_to(np.nan_to_num(p),trial.shape).copy()
    precision=1/rho[mix]-1
    prob[:,mix]=gen.beta(p[mix]*precision,(1-p[mix])*precision,size=(len(trial),mix.sum()))
    bb[target]=np.divide(gen.binomial(trial,prob),trial,out=np.full(trial.shape,np.nan),where=trial>0)
torch.manual_seed(seed)
rng=np.random.default_rng(seed)
generator=torch.Generator(device=device).manual_seed(seed)
posterior_generator=torch.Generator(device=device).manual_seed(seed+1)
started=time.perf_counter()
model=PerceiverZOIB(n_regions,len(classes),width,token_count).to(device)
if not vae_file.exists():
    data,states=cache_training()
    fit_vae()
    del data,states
ck=torch.load(vae_file,map_location='cpu',weights_only=True)
model.load_state_dict(ck['state'])
model.eval().requires_grad_(False)
moments=fit_moments(model,classes,training,audit,fit)
mu,cids=posterior_mean(fit)
_,_,res=conditional_residuals(mu,cids)
load=initialize_loadings(res,32,torch.Generator(device=device).manual_seed(seed+72))
z=draw_gaussian(ids,moments,(8,64),42)
methods={'BB':bb,'Four':decode_gaussian(z,ids,load,1.5,'关闭Copula',42),
         'SVD':decode_gaussian(z,ids,load,1.5,'Gaussian',42)}
real=training[test]
def counts(v):
    return np.array([(v==0).sum(),(v==1).sum(),np.isfinite(v).sum()])
records=[]
for c in classes:
    ix=labels[test]==c
    ref=real[ix].astype(float)
    valid=np.logical_and.reduce([np.isfinite(x[ix]).any(0) for x in [real,*methods.values()]])
    for k,x in methods.items():
        wd=column_wasserstein_1(ref,x[ix].astype(float))
        cell=100*wasserstein_distance(np.nanmean(ref,axis=1),np.nanmean(x[ix].astype(float),axis=1))
        records.append(dict(seed=seed,method=k,group=c,n=ix.sum(),support=valid.sum(),wd=wd[valid].mean(),cell=cell))
details=pd.DataFrame(records)
details.to_csv(output/'groups.csv',index=False)
summary=[]
for k,x in methods.items():
    sub=details[details.method==k]
    summary.append(dict(seed=seed,epoch=ck['epoch'],method=k,fit=len(fit),validation=len(val),target=len(test),
        wd=np.average(sub.wd,weights=sub.n),cell=np.average(sub.cell,weights=sub.n),
        endpoint=endpoint_inflation_error(counts(real),counts(x)),
        missing=100*wasserstein_distance(np.isnan(real).mean(1),np.isnan(x).mean(1))))
pd.DataFrame(summary).to_csv(output/'metrics.csv',index=False)
protocol=dict(input=path.name,coarse=len(classes),heldout_counts=counts(real).tolist(),
    heldout_missing=float(np.isnan(real).mean()),test_index_sha256=hashlib.sha256(test.tobytes()).hexdigest())
(output/'protocol.json').write_text(json.dumps(protocol))
print(summary)
print('DONE')