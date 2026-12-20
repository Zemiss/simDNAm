"""区域实验的平衡设计解码、逐亚类和跨亚类条件区间。"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import t

base=Path(__file__).resolve().parent
raw=Path(os.environ.get('KDD_RESULTS',base/'results'))
out=base/'summary'
splits={'Liu2023-cell':'Liu23','Liu2021':'Liu21','Tian2023':'Tian23',
        'Liu2023-10C_190411':'10C','Liu2023-12B_190314':'12B'}
def unpack(series,order):
    # 每区组每个锚点恰有一次注入，反排为原始锚点顺序。
    z=np.frombuffer(''.join(series).encode(),dtype='u1').reshape(-1,480)-48
    assert z.max()<=1
    return np.take_along_axis(z,order,1).astype(float)

def arm_scores(frame,order):
    values={}
    for name,x in frame.groupby('arm'):
        assert np.array_equal(x['repeat'],np.arange(400) if len(order)==20 else np.arange(400,2000))
        values[name]=[unpack(x[k],order) for k in ('bh_bits','fixed_bits','usable_bits')]
        assert (values[name][0]<=values[name][2]).all()
        assert (values[name][1]<=values[name][2]).all()
        assert (values[name][0].sum(1)<=(x.calls-x.false).to_numpy().reshape(-1,20).sum(1)).all()
        values[name].extend([100*(x.false/x.calls.clip(lower=1)).to_numpy().reshape(-1,20).mean(1),
                             100*(x.null_calls>0).to_numpy().reshape(-1,20).mean(1)])
    return (values[a] for a in ('native','block','independent'))

def estimate(a):
    return a.mean(),t.ppf(.975 if len(a)==20 else .995,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))

def summarize(fresh):
    prefix='fresh_' if fresh else 'region_'
    cycles=range(20,100) if fresh else range(20)
    blocks=[]; by_bin=[]; check={}; loci=[]
    for folder in sorted(raw.glob('fresh_*' if fresh else 'regional_*')):
        split,job=folder.name.split('_',1)[1].rsplit('_',1)
        atlas=splits[split]
        panel=pd.read_csv(folder/'anchors.csv.gz')
        f=pd.read_csv(folder/'trials.csv.gz',dtype={k+'_bits':str for k in ('bh','fixed','usable')})
        assert f.valid.between(0,480).all() and (f.false<=f.calls).all()
        assert (panel.n>=80).all() and (panel.eligible>=.8).all()
        if fresh:
            old=pd.read_csv(raw/('regional_'+split+'_atlas')/'anchors.csv.gz')
            extra=raw/(split+'_power')/'panels.csv.gz'
            if extra.exists():earlier=pd.read_csv(extra)
        for (ci,width),w in panel.groupby(['ci','width']):
            assert len(w)==480 and w.window.nunique()==480 and w.groupby(['high','level']).size().eq(80).all()
            key=(atlas,ci,width)
            shared=w.iloc[:,:14].reset_index(drop=True)
            if key in check:pd.testing.assert_frame_equal(check[key],shared)
            check[key]=shared
            if fresh:
                assert width==4
                def positions(t):
                    return {(v[0],int(v[1])) for v in t.window.str.rsplit('_',n=2)}
                before=positions(old[old.ci==ci])
                assert not positions(w)&(before|{(ch,pos+40000) for ch,pos in before})
                if extra.exists():assert not positions(w)&positions(earlier[earlier.subclass==w.subclass.iloc[0]])
            else:
                assert np.array_equal(w.window,panel[(panel.ci==ci)&(panel.width==2)].window)
        for (ci,b,thin,method),g in f.groupby(['ci','width','thin','method']):
            w=panel[(panel.ci==ci)&(panel.width==b)].reset_index(drop=True)
            order=np.array([np.random.default_rng([2035,ci,i]).permutation(480).argsort() for i in cycles])
            native,block,ind=arm_scores(g,order)
            info=dict(split=atlas,method=method,width=b,thin=thin,subclass=w.subclass.iloc[0])
            delta=(ind[0]-block[0])*100
            fixed=(ind[1]-block[1])*100
            level=w.level.to_numpy()
            high=w.high.to_numpy()
            if not thin:
                loci.append(pd.DataFrame(dict(**info,window=w.window,coverage=w.coverage,G=w.G,
                    level=level,high_coverage=high,target_G=w[method+'_G'],movable=w[method+'_movable'],delta=delta.mean(0),
                    native=100*native[0].mean(0),block=100*block[0].mean(0),fixed=fixed.mean(0))))
            for h in (False,True):
                for l in (0,1,2):
                    sel=(high==h)&(level==l)
                    by_bin.append(dict(**info,high=h,level=l,coverage=w.coverage[sel].mean(),G=w.G[sel].mean(),
                        native=100*native[0][:,sel].mean(),block=100*block[0][:,sel].mean(),
                        delta=delta[:,sel].mean(),fixed=fixed[:,sel].mean(),valid=100*block[2][:,sel].mean()))
            def gap(z):
                return z[:,level==2].mean(1)-z[:,level==0].mean(1)
            hi=delta[:,level==2].mean(1)
            lo=delta[:,level==0].mean(1)
            d=dict(delta=delta.mean(1),low=lo,mid=delta[:,level==1].mean(1),high=hi,contrast=hi-lo,
                fixed=fixed.mean(1),fixed_gap=gap(fixed),cov_low=delta[:,~high].mean(1),cov_high=delta[:,high].mean(1),
                cov_gap=delta[:,high].mean(1)-delta[:,~high].mean(1),native=100*native[0].mean(1),
                block=100*block[0].mean(1),independent=100*ind[0].mean(1),valid=100*block[2].mean(1),
                native_fdr=native[3],block_fdr=block[3],ind_fdr=ind[3],native_null=native[4],block_null=block[4],ind_null=ind[4])
            if fresh:
                # 复审后的敏感性分析。每个区组单独回归，同一训练设计矩阵用于所有方法。
                cov=w[['sd','coverage','eligible','mean','swappable']].to_numpy()
                design=np.column_stack([np.ones(len(w)),level==2,level==1,cov,cov**2])
                d['adjusted']=np.linalg.lstsq(design,delta.T,rcond=None)[0][1]
                d['sd_low']=w.sd[level==0].mean()
                d['sd_high']=w.sd[level==2].mean()
            blocks.append(pd.DataFrame(dict(**info,cycle=list(cycles),**d)))
    blocks=pd.concat(blocks,ignore_index=True)
    data=pd.concat(loci,ignore_index=True)
    keys=['split','method','width','thin']
    assert not blocks.duplicated([*keys,'subclass','cycle']).any()
    blocks.to_csv(out/(prefix+'cycles.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    data.to_csv(out/(prefix+'loci.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(by_bin).to_csv(out/(prefix+'bins.csv'),index=False)
    means=blocks.groupby([*keys,'subclass']).mean(numeric_only=True).drop(columns='cycle')
    means.to_csv(out/(prefix+'subclass.csv'))
    by_rep=blocks.groupby([*keys,'cycle']).mean(numeric_only=True)
    if fresh:
        primary=by_rep.loc['Liu23'].contrast.unstack('method')
        pairs=[]
        for seed in ('42','43','44'):
            for base_model in ('NoCop','Stat','Real'):
                other='Real' if base_model=='Real' else base_model+seed
                v=primary['N'+seed]-primary[other]
                avg,hw=estimate(v)
                pairs.append(dict(seed=seed,reference=other,diff=avg,lo=avg-hw,hi=avg+hw))
        pd.DataFrame(pairs).to_csv(out/'fresh_pairs.csv',index=False)
    stats=[]
    for (k,m),z in by_rep.groupby(['split','method']):
        a=z.droplevel(['split','method']).sort_index()
        ref=a.loc[4,False].sort_index()
        for (b,thin),r in a.groupby(['width','thin']):
            s=r.droplevel(['width','thin']).sort_index()
            row=dict(split=k,method=m,width=b,thin=thin)
            for name in s.columns:
                row[name],row[name+'_hw']=estimate(s[name])
            for name in ['delta','contrast','native','block','independent']:
                row[name+'_diff40'],row[name+'_diff40_hw']=estimate(s[name]-ref[name])
            stats.append(row)
    # 每次删除一条染色体的贡献，保留原始校正阈值，不把染色体当作独立供体。
    checks=[]
    for (label,m,b),x in data.groupby(['split','method','width']):
        chrom=x.window.str.split('_').str[0]
        def diff(q,col):
            avg=q.groupby(['subclass','level'])[col].mean().unstack()
            return (avg[2]-avg[0]).mean()
        gaps=[diff(x[chrom!=ch],'delta') for ch in chrom.unique()]
        checks.append(dict(split=label,method=m,width=b,classes=x.subclass.nunique(),
            g_train=100*x.G.mean(),g_target=100*x.target_G.mean(),g_gap=100*diff(x,'target_G'),
            movable=x.movable.mean(),delta=x.delta.mean(),contrast=diff(x,'delta'),
            min_omit=min(gaps),max_omit=max(gaps)))
    check=pd.DataFrame(checks)
    check.to_csv(out/(prefix+'chromosomes.csv'),index=False)
    summary=pd.DataFrame(stats)
    compare=summary[~summary.thin].merge(check,on=['split','method','width'],validate='one_to_one')
    for col in ('delta','contrast'):np.testing.assert_allclose(compare[col+'_x'],compare[col+'_y'],atol=1e-12)
    summary.to_csv(out/(prefix+'summary.csv'),index=False)
    print(summary.query("method=='Real'")[['split','width','thin','delta','delta_hw','low','high','contrast','contrast_hw','fixed_gap','cov_gap','valid']].round(2).to_string(index=False))

if __name__=='__main__':
    summarize(False)
    summarize(True)
