"""细胞级区域功效模拟。选窗和效应标尺仅来自外层训练细胞。"""
from scipy.special import stdtr
from evaluate.任务二.spike_in import observed_moments, score_spikes, split_groups

split=args[0] if args else 'Liu2023-cell'
fine='fine' in args
controls='controls' in args
pattern='pattern' in args
replication='replication' in args
folder=K/(split+('_pattern' if pattern else '_controls' if controls else '_fine' if fine else '_power'))
if replication:
    assert split=='Liu2023-cell'
    folder=K/(split+('_rep_pattern' if pattern else '_rep_power'))
folder.mkdir(exist_ok=True)
paths=inputs['scenarios'][split]
train=ad.read_h5ad(resolve(inputs['training'][split]))
ref=ad.read_h5ad(resolve(paths['真实留出']))
zoib=ad.read_h5ad(resolve(paths['Independent ZOIB']))
assert train.var_names.equals(ref.var_names) and zoib.var_names.equals(ref.var_names)
assert not len(train.obs_names.intersection(ref.obs_names))
y=ref.obs.Subclass.astype(str).to_numpy()
ty=train.obs.Subclass.astype(str).to_numpy()
zy=zoib.obs.Subclass.astype(str).to_numpy()
rng=np.random.default_rng(2027)
donor=np.empty(len(y),int)
for c in np.unique(y):
    donor[y==c]=rng.choice(np.flatnonzero(ty==c),sum(y==c))
files={'Stat43':'stat_43_272544/Refined32','Stat44':'stat_44_272544/Refined32',
       'StatInd':'stat_42_272544/Independent32','Stat':'stat_42_272544/Refined32','NoCop':'rank_42_272544/Independent32',
       'SVD':'rank_42_272544/SVD32','N42':'rank_42_272544/Refined32',
       'N43':'fit_43_272544/Refined32','N44':'fit_44_272544/Refined32'}
if replication:
    files={f'{name}{seed}':f'fit_{seed}_272544/{arm}32' for name,arm in
           [('NoCop','Independent'),('SVD','SVD'),('N','Refined')] for seed in (43,44)}
    files.update({f'Stat{s}':f'stat_{s}_272544/Refined32' for s in (43,44)})
if controls:
    matrices={}
elif split=='Liu2023-cell':
    matrices={k:np.load(K/(v+'.npy'),mmap_mode='r') for k,v in files.items()}
else:
    assert not set(train.obs.holdout_group)&set(ref.obs.holdout_group)
    matrices={}
    for name,key in [('N42','条件Gaussian'),('DiT','DiT')]:
        item=ad.read_h5ad(resolve(paths[key]))
        assert np.array_equal(item.obs.Subclass.astype(str),y) and item.var_names.equals(ref.var_names)
        matrices[name]=item.X
chrom,start,_=zip(*(v.rsplit('_',2) for v in ref.var_names))
start=np.asarray(start,int)
chrom=np.array(chrom)
first=np.flatnonzero(np.isin(chrom,[f'chr{i}' for i in range(1,20)]) & ((start-1)%40000==0))
first=first[first+3<len(start)]
first=first[(chrom[first]==chrom[first+3])&(start[first+3]-start[first]==30000)]
def regions(x,rows,j):
    a=x[np.ix_(rows,(j[:,None]+np.arange(4)).ravel())].reshape(len(rows),len(j),4)
    n=np.isfinite(a).sum(2)
    return np.nansum(a,axis=2,dtype=np.float64)/np.where(n>=2,n,np.nan)
def run_method(name,x,scale,ci):
    out=[]
    for rep in range(100 if fine else 40):
        random=np.random.default_rng([2028 if fine else 2027,ci,rep])
        s=np.zeros(len(scale),int)
        j=random.choice(len(s),len(s)//20,replace=False)
        s[j[::2]]=1
        s[j[1::2]]=-1
        left,right=split_groups(sources,len(x),random)
        left,right=random.permutation(left),random.permutation(right)
        assert not len(np.intersect1d(left,right)) and min(len(left),len(right))>=100
        for n in ((70,75,80,85,90) if fine else (20,40,60,80,100)):
            a,m,v=observed_moments(x[left[:n]])
            b,u,w=observed_moments(x[right[:n]])
            room=np.where(s==1,1-m,m)
            for eff in ((.6,) if fine else (0.,.3,.6,1.)):
                # 有界仿射注入的解析矩。掩码不变，无法实现目标的区域按未检出处理。
                shift=scale*eff*s
                feasible=(s==0)|(room>=abs(shift))
                f=np.divide(abs(shift),room,out=np.zeros_like(shift),where=(room>0)&feasible)
                delta=m+shift-u
                with np.errstate(divide='ignore',invalid='ignore'):
                    e1=v*(1-f)**2/a
                    e2=w/b
                    df=(e1+e2)**2/(e1**2/(a-1)+e2**2/(b-1))
                    p=2*stdtr(df,-abs(delta)/np.sqrt(e1+e2))
                ok=(a>=10)&(b>=10)&feasible&np.isfinite(p)
                truth=s if eff else np.zeros_like(s)
                result=score_spikes(np.where(ok,p,1.),delta,truth)
                out.append(dict(method=name,subclass=c,repeat=rep,n=n,effect=eff,valid=ok.sum(),
                    infeasible=((~feasible)&(s!=0)).sum(),calls=result['检出区域数'],correct=result['同方向检出数'],
                    false=result['假发现数'],power=result['有方向召回率'],fdr=result['实测FDR']))
    return out
spread=[]
panels=[]
results=[]
for ci,c in enumerate(sorted(k for k in np.unique(y) if sum(y==k)>=200)):
    rows=np.flatnonzero(y==c)
    sources=ref.obs.source_dataset.to_numpy()[rows]
    j=np.random.default_rng([2027,ci]).choice(first,24000,replace=False)
    tr=regions(train.X,np.flatnonzero(ty==c),j)
    count,mean,var=observed_moments(tr)
    ok=(count>=.8*len(tr))&(var>0)&(np.minimum(mean,1-mean)>=1.5*np.sqrt(var))
    j,scale=j[ok][:4000],np.sqrt(var[ok][:4000])
    assert len(j)==4000,len(j)
    panels.append(pd.DataFrame(dict(subclass=c,window=ref.var_names[j],sd=scale)))
    masked=zoib.X[np.flatnonzero(zy==c)].copy()
    masked[np.isnan(train.X[donor[rows]])]=np.nan
    methods={'Real':regions(ref.X,rows,j),'ZOIBM':regions(masked,np.arange(len(rows)),j)}
    if controls:
        # 整行先导池与真实值逐窗置换，分别隔离重用训练数据与残差依赖。
        methods={'Real':methods['Real']}
        pool=regions(train.X,np.flatnonzero(ty==c),j)
        for draw in range(5):
            random=np.random.default_rng([2029,ci,draw])
            methods[f'Pilot{draw}']=pool[random.choice(len(pool),len(rows),replace=False)]
        z=ref.X[np.ix_(rows,(j[:,None]+np.arange(4)).ravel())].copy()
        for draw in range(3):
            random=np.random.default_rng([2030,ci,draw])
            w=z.copy()
            for col in w.T:
                obs=np.isfinite(col)
                col[obs]=random.permutation(col[obs])
            assert np.array_equal(np.isnan(z),np.isnan(w))
            assert np.array_equal(np.sort(z,axis=0),np.sort(w,axis=0),equal_nan=True)
            methods[f'Shuffle{draw}']=regions(w,np.arange(len(rows)),np.arange(0,w.shape[1],4))
    methods.update({k:regions(x,rows,j) for k,x in matrices.items()})
    if pattern:
        # 在每个区域的相同四位观测模式内置换，保留与局部掩码的关系。
        original={'Real':ref.X,**{k:v for k,v in matrices.items() if k in ['N42','NoCop','Stat']}}
        if replication:
            original={k:v for k,v in matrices.items() if not k.startswith('SVD')}
        methods={}
        for key,x in original.items():
            z=x[np.ix_(rows,(j[:,None]+np.arange(4)).ravel())]
            codes=(np.isfinite(z).reshape(len(rows),-1,4)@[1,2,4,8]).repeat(4,axis=1)
            order=codes.argsort(axis=0,kind='stable')
            for draw in range(3):
                random=np.random.default_rng([2031,ci,draw])
                shuffled=(codes+random.random(z.shape)).argsort(axis=0)
                assert np.array_equal(np.take_along_axis(codes,shuffled,0),np.take_along_axis(codes,order,0))
                w=np.empty_like(z)
                np.put_along_axis(w,order,np.take_along_axis(z,shuffled,0),axis=0)
                assert np.array_equal(np.isnan(w),np.isnan(z))
                methods[f'{key}_{draw}']=regions(w,np.arange(len(rows)),np.arange(0,w.shape[1],4))
    for k,x in methods.items():
        count,mean,variance=observed_moments(x)
        spread.append(pd.DataFrame(dict(method=k,subclass=c,window=ref.var_names[j],obs=count,mu=mean,sd=np.sqrt(variance))))
        results.extend(run_method(k,x,scale,ci))
        print(c,k,len(results))
if not fine:
    pd.concat(spread).to_csv(folder/'spread.csv.gz',index=False)
    pd.concat(panels).to_csv(folder/'panels.csv.gz',index=False)
pd.DataFrame(results).to_csv(folder/'power.csv.gz',index=False)
print('DONE')
