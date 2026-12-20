"""五个留出划分的配对区域机制实验。运行方式见 reproduce.sh 和区域机制协议。"""
from evaluate.任务二.spike_in import split_groups
from scipy.stats import rankdata
exec(compile(source('experiments/kdd/regional_metric.py'),'regional_metric','exec'))
split,task=args[:2]
fresh='fresh' in args
folder=K/(('fresh_' if fresh else 'regional_')+split+'_'+task)
folder.mkdir(exist_ok=True)
paths=inputs['scenarios'][split]
tr=ad.read_h5ad(resolve(inputs['training'][split]))
ref=ad.read_h5ad(resolve(paths['真实留出']))
assert not tr.obs_names.intersection(ref.obs_names).size and tr.var_names.equals(ref.var_names)
if 'holdout_group' in tr.obs:assert not set(tr.obs.holdout_group)&set(ref.obs.holdout_group)
labels=tr.obs.Subclass.astype(str).to_numpy()
y=ref.obs.Subclass.astype(str).to_numpy()
methods={}
if task=='atlas':
    methods['Real']=ref.X
    gen=ad.read_h5ad(resolve(paths['条件Gaussian']))
    assert ref.var_names.equals(gen.var_names) and np.array_equal(y,gen.obs.Subclass.astype(str))
    methods['N42']=gen.X
else:
    assert split=='Liu2023-cell'
    seed=int(task)
    tag='rank' if seed==42 else 'fit'
    for key,mode,arm in [('NoCop',tag,'Independent'),('Stat','stat','Refined'),('N',tag,'Refined')]:
        if key=='N' and seed==42:continue
        methods[key+task]=np.load(K/f'{mode}_{seed}_272544'/(arm+'32.npy'),mmap_mode='r')
    assert all(v.shape==ref.shape for v in methods.values())
chrom,start,_=zip(*(v.rsplit('_',2) for v in ref.var_names))
start=np.array(start,int)
chrom=np.array(chrom)
j=np.flatnonzero(((start-1)%80000==0)&np.isin(chrom,['chr'+str(i) for i in range(1,23 if split=='Tian2023' else 20)]))
j=j[j+7<len(start)]
j=j[(start[j+7]==start[j]+70000)&(chrom[j]==chrom[j+7])]
assert np.all(start[j[:,None]+np.arange(8)]==start[j,None]+10000*np.arange(8))
if fresh:
    j=np.sort(np.r_[j,j+4])
    prior=pd.read_csv(K/f'regional_{split}_atlas'/'anchors.csv.gz')
    original=K/f'{split}_power'/'panels.csv.gz'
    if split.startswith('Liu2023'):assert original.is_file()
    old=pd.read_csv(original) if original.is_file() else None

def block(x,rows,anchors,b):
    a=x[np.ix_(rows,(anchors[:,None]+np.arange(b)).ravel())]
    return np.ascontiguousarray(a.reshape(len(rows),-1,b).transpose(1,0,2),dtype='float64')
def bits(x):
    return ''.join(np.where(x,'1','0'))
def run(x,source_ids,sd,b,thin,ci):
    result=[]
    for cycle in (range(20,100) if fresh else range(20)):
        design=np.random.default_rng([2035,ci,cycle]).permutation(480).reshape(20,24)
        for rr,h in enumerate(design):
            rep=cycle*20+rr
            rng=np.random.default_rng([2036,ci,rep])
            l,r=split_groups(source_ids,len(source_ids),rng)
            left,right=rng.permutation(l)[:40],rng.permutation(r)[:40]
            assert len(left)==len(right)==40 and not np.intersect1d(left,right).size
            sign=np.zeros(480,int)
            sign[h[:12]]=1
            sign[h[12:]]=-1
            z=x
            if thin:
                z=np.where(np.random.default_rng([2037,ci,rep]).random(x.shape)<.25,np.nan,x)
            seed=np.random.SeedSequence([2038,ci,rep,b]).generate_state(1)[0]
            obs=paired(z,source_ids,int(seed))
            correct,fixed,null,called,false,valid=detect(obs,left,right,sign,sd)
            for a,name in enumerate(['native','block','independent']):
                result.append((rep,name,null[a],called[a],false[a],valid[a].sum(),
                    bits(correct[a,h]),bits(fixed[a,h]),bits(valid[a,h])))
    return pd.DataFrame(result,columns=['repeat','arm','null_calls','calls','false','valid','bh_bits','fixed_bits','usable_bits'])

frames=[]
records=[]
for ci,c in enumerate(sorted(k for k in np.unique(y) if sum(y==k)>=80)):
    rows=np.flatnonzero(y==c)
    fit=np.flatnonzero(labels==c)
    ids=pd.factorize(ref.obs.source_dataset.iloc[rows])[0]
    train_ids=pd.factorize(tr.obs.source_dataset.iloc[fit])[0]
    assert ids.min()>=0 and train_ids.min()>=0
    # 保持随机顺序，只读到已有足够多同时合格的锚点为止。
    good=[]
    pool=j
    if fresh:
        before=tr.var_names.get_indexer(prior[(prior.subclass==c)&(prior.width==4)].window)
        assert len(before)==480 and before.min()>=0
        pool=np.setdiff1d(j,np.r_[before,before+4])
        if old is not None:
            skip=tr.var_names.get_indexer(old[old.subclass==c].window)
            assert (skip>=0).all()
            pool=np.setdiff1d(pool,skip)
    for candidates in np.array_split(np.random.default_rng([2039 if fresh else 2034,ci]).permutation(pool),32):
        a=block(tr.X,fit,candidates,4 if fresh else 8)
        ok=np.ones(len(a),bool)
        for b in ([4] if fresh else [2,4,8]):
            size,mean,sd,_,_,score=metrics(a[:,:,:b],train_ids).T
            ok&=(size>=.8)&(sd>0)&(np.minimum(mean,1-mean)>=1.5*sd)&np.isfinite(score)
        good.extend(candidates[ok])
        if len(good)>=480:break
    assert len(good)>=480,(c,len(good))
    anchors=np.array(good[:480])
    print('panel',c,len(rows),len(fit),flush=True)
    for b in ([4] if fresh else [2,4,8]):
        fit_stats=metrics(block(tr.X,fit,anchors,b),train_ids)
        sd=fit_stats[:,2]
        high=rankdata(fit_stats[:,3],method='ordinal')>240
        level=np.zeros(480,int)
        for flag in (False,True):
            ix=np.flatnonzero(high==flag)
            level[ix]=(rankdata(fit_stats[ix,5],method='ordinal').astype(int)-1)//80
        part=pd.DataFrame(fit_stats,columns=['eligible','mean','sd','coverage','swappable','G'])
        part=part.assign(window=ref.var_names[anchors],high=high,level=level,subclass=c,ci=ci,width=b,n=len(rows),train_n=len(fit))
        for method,x in methods.items():
            cube=block(x,rows,anchors,b)
            table=metrics(cube,ids)
            part[method+'_G']=table[:,5]
            part[method+'_movable']=table[:,4]
            for thin in ([False,True] if b==4 and not fresh else [False]):
                frame=run(cube,ids,sd,b,thin,ci)
                records.append(frame.assign(method=method,ci=ci,width=b,thin=thin))
            print(c,b,method,'elapsed',round(time.perf_counter(),1),flush=True)
        frames.append(part)
pd.concat(frames).to_csv(folder/'anchors.csv.gz',index=False)
pd.concat(records).to_csv(folder/'trials.csv.gz',index=False)
print('DONE')
