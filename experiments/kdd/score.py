"""统一评分，在同一比较组内对可评分的 A1 窗口和 A2 区域对取交集。"""
from io import StringIO
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from data.evaluation import natural_reference_statistics, select_features, imputed_features
from evaluate.任务一.A2.genomic_distance import genomic_distance_error
from evaluate.任务一.A3.metrics import milisi
from evaluate.任务一.A1.metrics import column_wasserstein_1,endpoint_inflation_error
from concurrent.futures import ThreadPoolExecutor

split, group=args
folder=K/(split+'_'+group)
folder.mkdir(exist_ok=True)
paths=inputs['scenarios'][split]
tr=ad.read_h5ad(resolve(inputs['training'][split]))
ref=ad.read_h5ad(resolve(paths['真实留出']))
assert not len(tr.obs_names.intersection(ref.obs_names)) and tr.var_names.equals(ref.var_names)
if 'holdout_group' in tr.obs:
    assert not set(tr.obs.holdout_group)&set(ref.obs.holdout_group)
print(split,tr.shape,ref.shape)
d=ref.n_vars
y=ref.obs.Subclass.astype(str).to_numpy()
labels=tr.obs.Subclass.astype(str).to_numpy()
data={'训练参照':tr,'真实数据':ref}
def add(key,x):
    assert x.shape==ref.shape
    data[key]=ad.AnnData(x,obs=ref.obs[['Subclass']].copy(),var=ref.var.copy())
def aligned(key):
    item=ad.read_h5ad(resolve(paths[key]))
    assert item.var_names.equals(ref.var_names)
    q=item.obs.Subclass.astype(str).to_numpy()
    idx=np.argsort(q,kind='stable')[np.argsort(np.argsort(y,kind='stable'))]
    assert np.array_equal(q[idx],y)
    return item.X[idx]
if group=='main':
    mask=np.zeros(ref.shape,bool)
    r=np.random.default_rng(2027)
    for c in np.unique(y):
        sampled=r.choice(np.flatnonzero(labels==c),sum(y==c))
        mask[y==c]=np.isnan(tr.X[sampled])
    for k,key in [('ZOIB','Independent ZOIB'),('PCA','PCA-GMM')]:
        x=aligned(key)
        assert np.isfinite(x).all()
        add(k,x)
        add(k+'M',np.where(mask,np.nan,x))
    add('sim',aligned('条件Gaussian'))
    add('DiT',aligned('DiT'))
else:
    for mode,seed in [('stat',42),('stat',43),('stat',44),('rank',42),('fit',43),('fit',44)]:
        if group=='rank' and mode!='rank':continue
        for arm in (['Refined'+str(k) for k in [8,16,32,64,128]] if group=='rank' else
                    ['Independent32','SVD32','Refined32']+([] if mode=='stat' else ['Interior32'])):
            path=K/f'{mode}_{seed}_{d}'/(arm+'.npy')
            add(f'{mode}{seed}_{arm}',np.load(path,mmap_mode='r'))
            if group!='rank':
                assert np.array_equal(np.isnan(data[f'{mode}{seed}_{arm}'].X),np.isnan(data[f'{mode}{seed}_Independent32'].X))
methods=list(data)[2:]
rows={k:np.arange(len(v)) for k,v in data.items()}
print('loaded',methods)
a2,protocol=genomic_distance_error(data,rows,methods,d,seed=42,excluded_pairs_csv=StringIO(source('simDNAm/内部固定区域对.csv')),
    match_source='holdout_group' not in tr.obs,min_cells=50 if split=='Tian2023' else 100,autosome_count=22 if split=='Tian2023' else 19)
assert protocol['有效亚类'],protocol
(folder/'distance.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=1))
prof={k:np.array([v['各层平均 Pearson'] for v in protocol['分层结果'] if v['方法']==k]) for k in ['真实留出',*methods]}
print('A2',a2)
fill,anova=natural_reference_statistics(tr,rows['训练参照'],d)
features=select_features(anova,50000)
def values(k):
    return imputed_features(data[k],rows[k],features,fill)
pca=PCA(n_components=50,svd_solver='randomized',random_state=42)
pca.fit(values('训练参照'))
pc=pca.transform(values('真实数据'))
def cell(x):
    finite=np.isfinite(x).sum(1)
    return 100*(1-finite/d),np.nansum(x,axis=1,dtype=np.float64)/finite,np.array([(x==0).sum(),(x==1).sum(),finite.sum()])
miss,means,ep=cell(ref.X)
summary=[]
for k,a in a2.itertuples(index=False,name=None):
    m,u,e=cell(data[k].X)
    mix=milisi(pc,y,pca.transform(values(k)),y,30)[0]
    het=sum(sum(y==c)*wasserstein_distance(means[y==c],u[y==c]) for c in np.unique(y))/len(y)
    summary.append(dict(method=k,A2=a,raw=np.abs(prof[k]-prof['真实留出']).mean(),mix=mix,
        endpoint=endpoint_inflation_error(ep,e),missing=wasserstein_distance(miss,m),cell=100*het))
pd.DataFrame(summary).to_csv(folder/'partial.csv',index=False)
print('PCA done')
def score(c):
    ii=np.flatnonzero(y==c)
    a=np.zeros((len(methods),4))
    for i in range(0,d,4096):
        xs=[data[k].X[ii,i:i+4096].astype('float64') for k in ['真实数据',*methods]]
        common=np.logical_and.reduce([np.isfinite(v).any(0) for v in xs])
        for j,x in enumerate(xs[1:]):
            w=column_wasserstein_1(xs[0],x)
            a[j]+=[np.nansum(w),np.isfinite(w).sum(),w[common].sum(),common.sum()]
    return [dict(method=k,subclass=c,n=len(ii),wd=v[0]/v[1],support=v[1],common=v[2]/v[3],shared=v[3]) for k,v in zip(methods,a)]
column_wasserstein_1(np.ones((2,2)),np.ones((2,2)))
with ThreadPoolExecutor(max_workers=4) as pool:
    details=pd.DataFrame([v for part in pool.map(score,np.unique(y)) for v in part])
details.to_csv(folder/'marginal.csv',index=False)
for s in summary:
    z=details[details.method==s['method']]
    for k in ['wd','common']:s[k]=np.average(z[k],weights=z.n)
pd.DataFrame(summary).to_csv(folder/'metrics.csv',index=False)
print('DONE')
