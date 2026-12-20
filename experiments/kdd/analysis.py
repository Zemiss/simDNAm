"""从复算明细生成可复核的汇总和 LaTeX 表格行。"""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
raw=Path(os.environ.get('KDD_RESULTS',here/'results'))
out=here/'summary'
tex=here.parents[1]/'KDD'/'tables'
for p in (out,tex):p.mkdir(exist_ok=True)
splits={'Liu2023-cell':'Liu23','Liu2021':'Liu21','Tian2023':'Tian23',
        'Liu2023-10C_190411':'10C','Liu2023-12B_190314':'12B'}
names={'ZOIB':'ZOIB','ZOIBM':'ZOIB+M','PCA':'PCA-GMM','PCAM':'PCA-GMM+M','sim':'simDNAm','DiT':'DiT'}
def write(name,rows):
    (tex/(name+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf8')
def line(*x):
    return ' & '.join(map(str,x))+r' \\'
def metrics(x):
    return [f'{x.common:.4f}',f'{x.endpoint:.2f}',f'{x.missing:.2f}',f'{1000*x.A2:.2f}',f'{1000*x.raw:.2f}',f'{x.mix:.3f}',f'{x.cell:.2f}']
main=[]; panels=[]
for split,label in splits.items():
    path=raw/(split+'_main')
    main.append(pd.read_csv(path/'metrics.csv').assign(split=label))
    p=json.loads((path/'distance.json').read_text(encoding='utf8'))
    for v in p['分层结果']:
        panels.append([label,v['亚类'],v['方法'],*v['各层平均 Pearson']])
main=pd.concat(main)
main.to_csv(out/'main.csv',index=False)
pd.DataFrame(panels,columns=['split','subclass','method','10','20-50','60-100','110-500','510-2000','5000-10000']).to_csv(out/'distance.csv',index=False)
for name,parts in [('main',list(splits.values())[:3]),('holdout',['10C','12B'])]:
    rows=[]
    for k in parts:
        if rows:rows.append(r'\midrule')
        for j,x in enumerate(main[main.split==k].itertuples()):
            rows.append(line(k if j==0 else '',names[x.method],*metrics(x)))
    write(name,rows)

def crossing(z):
    z=z.sort_values('n')
    n=z.n.to_numpy()
    y=z.power.to_numpy()
    ok=np.flatnonzero(y>=.8)
    if not len(ok) or ok[0]==0:return np.nan
    j=ok[0]
    return n[j-1]+(n[j]-n[j-1])*(.8-y[j-1])/(y[j]-y[j-1])

curves=[]; sizes=[]; errors=[]; spreads=[]; paired=[]; fine=[]; threshold=[]
for split,k in splits.items():
    if not split.startswith('Liu2023'):continue
    path=raw/(split+'_power')
    a=pd.read_csv(path/'power.csv.gz')
    if k=='Liu23':
        replication=pd.read_csv(raw/(split+'_rep_power')/'power.csv.gz')
        for name in set(a.method)&set(replication.method):
            pd.testing.assert_frame_equal(a[a.method==name].reset_index(drop=True),replication[replication.method==name].reset_index(drop=True))
        a=pd.concat([a,replication[~replication.method.isin(a.method)]])
    control=raw/(split+'_controls')
    alt=pd.read_csv(control/'power.csv.gz')
    pd.testing.assert_frame_equal(a[a.method=='Real'].reset_index(drop=True),alt[alt.method=='Real'].reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.read_csv(path/'panels.csv.gz'),pd.read_csv(control/'panels.csv.gz'))
    a=pd.concat([a,alt[alt.method!='Real']])
    follow=pd.read_csv(raw/(split+'_fine')/'power.csv.gz')
    b=follow.query('n==80').groupby(['repeat','method']).power.mean().unstack()*100
    for name,series in [('Real',b.Real),('N42',b.N42),('gap',b.N42-b.Real)]:
        fine.append(dict(split=k,method=name,mean=series.mean(),lo=series.mean()-1.96*series.sem(),hi=series.mean()+1.96*series.sem()))
    # 每个重复先对亚类等权平均。所有方法和样本量共用重复编号。
    weights=np.random.default_rng(2032).multinomial(100,np.full(100,.01),size=2000)/100
    estimates={}
    for method,frame in follow.groupby('method'):
        m=frame.pivot_table(index='repeat',columns='n',values='power')
        assert m.shape==(100,5) and not m.isna().any().any()
        y=np.vstack((m.mean().values,weights@m.to_numpy()))
        n=m.columns.to_numpy()
        hit=y>=.8
        bracket=hit.any(1)&~hit[:,0]
        idx=np.flatnonzero(bracket)
        j=hit[idx].argmax(1)
        z=np.full(len(y),np.nan)
        z[idx]=n[j-1]+(n[j]-n[j-1])*(.8-y[idx,j-1])/(y[idx,j]-y[idx,j-1])
        estimates[method]=z
    for method,z in estimates.items():
        gap=z-estimates['Real']
        ok=np.isfinite(gap[1:])
        lo,hi=np.quantile(gap[1:],[.025,.975]) if ok.all() else (np.nan,np.nan)
        threshold.append(dict(split=k,method=method,n80=z[0],real=estimates['Real'][0],
            bias=gap[0],lo=lo,hi=hi,paired=int(ok.sum())))
    assert not a.duplicated(['method','subclass','effect','n','repeat']).any()
    assert a.groupby(['method','subclass','effect','n']).size().eq(40).all()
    assert a.query('effect==0').power.isna().all()
    assert np.allclose(a.fdr,a.false/a.calls.clip(lower=1))
    s=pd.read_csv(path/'spread.csv.gz')
    h=pd.read_csv(control/'spread.csv.gz')
    s=pd.concat([s,h[h.method!='Real']])
    sr=s[s.method=='Real'].set_index(['subclass','window'])
    for m,v in s.groupby('method'):
        v=v.set_index(['subclass','window'])
        spreads.append(dict(split=k,method=m,sd_ratio=(v.sd/sr.sd).median(),sd_MAE=(v.sd-sr.sd).abs().mean(),
                            observed_ratio=(v.obs/sr.obs).median()))
    keys=['subclass','effect','n']
    g=a.groupby(['method',*keys],as_index=False)[['power','fdr','valid','infeasible']].mean()
    g=g.merge(g[g.method=='Real'][keys+['power','fdr']],on=keys,suffixes=('','_real'),validate='many_to_one')
    g['error']=100*(g.power-g.power_real)
    g['split']=k
    curves.append(g)
    for (m,c,e),v in g.query('effect>0').groupby(['method','subclass','effect']):
        sizes.append(dict(split=k,method=m,subclass=c,effect=e,n80=crossing(v),
                          grid=v.loc[v.power>=.8,'n'].min()))
    # 配对重抽重复编号。各亚类独立，方法和所有 n、效应共用索引。
    pos=a[a.effect>0]
    r=np.random.default_rng(2027)
    weights=r.multinomial(40,np.full(40,1/40),size=(len(a.subclass.unique()),2000))/40
    samples={}
    for m,v in g.groupby('method'):
        byclass=[]
        for i,c in enumerate(sorted(v.subclass.unique())):
            b=pos[pos.subclass==c].pivot(index=['repeat','effect','n'],columns='method',values='power')
            delta=(b[m]-b.Real).to_numpy().reshape(40,15)
            byclass.append(np.abs(weights[i]@delta).mean(1)*100)
        boot=np.mean(byclass,0)
        samples[m]=boot
        # 以配对重复的 Monte Carlo 标准差报告模拟精度。
        errors.append(dict(split=k,method=m,mae=v.error.abs().mean(),bias=v.error.mean(),mcse=boot.std(ddof=1),
            medium=v[v.effect==.6].error.abs().mean(),FDR=100*v[v.effect>0].fdr.mean(),
            null=100*v[v.effect==0].fdr.mean(),infeasible=v.infeasible.mean()))
    for ref in ('N42','N43','N44'):
        if ref not in samples:continue
        for m,v in samples.items():
            lo,hi=np.quantile(samples[ref]-v,[.025,.975])
            paired.append(dict(split=k,contrast=ref+'-'+m,lo=lo,hi=hi))
pd.DataFrame(threshold).to_csv(out/'fine_crossing.csv',index=False)
pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
pd.DataFrame(fine).to_csv(out/'decision.csv',index=False)
curve=pd.concat(curves)
common=curve[curve.subclass.isin(['L2/3 IT CTX Glut','L6 CT CTX Glut'])].copy()
common['abs_error']=common.error.abs()
common.groupby(['split','method']).abs_error.mean().to_csv(out/'common.csv')
curve.to_csv(out/'curves.csv',index=False)
pd.DataFrame(spreads).to_csv(out/'spread.csv',index=False)
sizes=pd.DataFrame(sizes)
keys=['split','subclass','effect']
sizes=sizes.merge(sizes[sizes.method=='Real'][keys+['n80','grid']],on=keys,suffixes=('','_real'),validate='many_to_one')
sizes['abs_error']=(sizes.n80-sizes.n80_real).abs()
sizes.to_csv(out/'n80.csv',index=False)
err=pd.DataFrame(errors).merge(sizes.groupby(['split','method'],as_index=False).agg(
    n80_error=('abs_error','mean'),pairs=('abs_error','count')),on=['split','method'])
err.to_csv(out/'errors.csv',index=False)
ctrl=err[err.method.str.startswith(('Pilot','Shuffle'))].copy()
ctrl['arm']=ctrl.method.str[:-1]
ctrl=ctrl.merge(curve.query("effect==.6 and n==80").groupby(['split','method'],as_index=False).power.mean())
ctrl.groupby(['split','arm'])[['mae','n80_error','FDR','null','power']].mean().to_csv(out/'controls.csv')

pretty={'Real':'Real','ZOIBM':'ZOIB+M','StatInd':'Statistical','Stat':'Stat.+cop. (42)','Stat43':'Stat.+cop. (43)','Stat44':'Stat.+cop. (44)',
        'NoCop':'Neural (42)','NoCop43':'Neural (43)','NoCop44':'Neural (44)',
        'SVD':'Neural+SVD (42)','SVD43':'Neural+SVD (43)','SVD44':'Neural+SVD (44)','N42':'simDNAm (42)','N43':'simDNAm (43)','N44':'simDNAm (44)','DiT':'DiT'}
def f(v):
    return f'{v:.2f}' if np.isfinite(v) else '--'
def powerrows(k):
    rows=[]
    for m,name in pretty.items():
        z=err[(err.split==k)&(err.method==m)]
        if z.empty:continue
        x=z.iloc[0]
        rows.append(line(name, f(x.mae) if m!='Real' else '--',f(x.FDR),f(x.null),f(x.n80_error) if m!='Real' else '--'))
    pilot=err[(err.split==k)&err.method.str.startswith('Pilot')].mean(numeric_only=True)
    rows.insert(1,line('Pilot pools',f(pilot.mae),f(pilot.FDR),f(pilot.null),f(pilot.n80_error)))
    return rows
write('power',powerrows('Liu23'))
write('shift',[k+' / '+row for k in ['10C','12B'] for row in powerrows(k)])
rank=pd.read_csv(raw/'Liu2023-cell_rank/metrics.csv')
rt=pd.read_csv(raw/'rank_42_272544/time.csv')
rows=[]
for x in rank.itertuples():
    r=int(x.method.split('Refined')[1])
    t=rt[rt['rank']==r].set_index('stage')
    rows.append(line(r,f'{x.common:.4f}',f'{x.A2*1000:.2f}',f'{x.raw*1000:.2f}',f'{x.mix:.3f}',
        f'{t.loc["copula_fit","seconds"]:.1f}',f'{t.loc["Refined","seconds"]:.1f}'))
write('rank',rows)
time=pd.concat([pd.read_csv(p) for p in raw.glob('scale_*/time.csv')])
assert set(time.M)=={4096,16384,65536,131072,272544}
times=[]
for m,v in time.groupby('M'):
    assert len(v)==4 and set(v.stage)=={'decoder_prior','residuals','copula_fit','Refined'}
    t=v.set_index('stage').seconds
    times.append(dict(M=m,decoder=t.decoder_prior,residual=t.residuals,fit=t.copula_fit,total=t.decoder_prior+t.residuals+t.copula_fit,
        gen=t.Refined,gpu=v.peak_gpu_GiB.max(),rss=v.peak_rss_GiB.max()))
pd.DataFrame(times).to_csv(out/'time.csv',index=False)
write('scale',[line(f"{x['M']:,}",*[f'{v:.1f}' if k not in ('gpu','rss') else f'{v:.2f}' for k,v in x.items() if k!='M']) for x in times])
mechanism=pd.read_csv(raw/'Liu2023-cell_mechanism/metrics.csv')
mechanism[['family','seed','arm']]=mechanism.method.str.extract(r'([a-z]+)(\d+)_(\w+)32')
mechanism.family=mechanism.family.replace({'rank':'Neural','fit':'Neural','stat':'Stat.'})
assert mechanism.shape[0]==21
avg=mechanism.groupby(['family','arm']).mean(numeric_only=True)
avg.to_csv(out/'mechanism.csv')
rows=[];full=[]
for family in ['Stat.','Neural']:
    if rows:rows.append(r'\midrule')
    for arm,modelname in [('Independent','none'),('SVD','SVD'),('Refined','refined'),('Interior','no atoms')]:
        if (family,arm) not in avg.index:continue
        v=avg.loc[family,arm]
        rows.append(line(family,modelname,*metrics(v)))
        for x in mechanism[(mechanism.family==family)&(mechanism.arm==arm)].itertuples():
            full.append(line(family,modelname,x.seed,*metrics(x)))
write('factor',rows)
write('individual',full)

pattern=[]
for split,label in splits.items():
    if not split.startswith('Liu2023'):continue
    base=raw/(split+'_power')
    perm=raw/(split+'_pattern')
    pd.testing.assert_frame_equal(pd.read_csv(perm/'panels.csv.gz'),pd.read_csv(base/'panels.csv.gz'))
    keys=['subclass','effect','n','repeat']
    x=pd.read_csv(base/'power.csv.gz').set_index(keys)
    z=pd.read_csv(perm/'power.csv.gz').set_index(keys)
    if label=='Liu23':
        x=pd.concat([x,replication[replication.method.str.startswith('NoCop')].set_index(keys)])
        z=pd.concat([z,pd.read_csv(raw/(split+'_rep_pattern')/'power.csv.gz').set_index(keys)])
    for m,a in z.groupby('method'):
        name,draw=m.split('_')
        d=100*(a.power-x[x.method==name].power)
        q=d.reset_index().query("effect==.6 and n==80")
        pattern.append(dict(split=label,method=name,draw=draw,shift=q.power.mean(),
                            avg_shift=d.mean(),mae=d.groupby(keys[:3]).mean().abs().mean()))
pd.DataFrame(pattern).to_csv(out/'pattern.csv',index=False)
print(pd.DataFrame(pattern).groupby(['split','method']).mean(numeric_only=True).round(4))


grid=[]
for e in [0.,.3,.6,1.]:
    if grid:grid.append(r'\midrule')
    for n in [20,40,60,80,100]:
        subset=curve[(curve.split=='Liu23')&(curve.effect==e)&(curve.n==n)]
        cells=[]
        for methods in [['Real'],['ZOIBM'],['Stat','Stat43','Stat44'],['N42','N43','N44']]:
            v=subset[subset.method.isin(methods)]
            cells.extend([f(100*v.power.mean()),f(100*v.fdr.mean())])
        grid.append(line(f'{e:.1f}',n,*cells))
write('grid',grid)

# 计数面板有不同的特征轴，单独汇总。
counts=pd.concat([pd.read_csv(raw/f'counts_{s}'/'metrics.csv') for s in (42,43,44)])
means=counts.groupby('method',sort=False)[['wd','endpoint','missing','cell']].mean()
means.to_csv(out/'counts.csv')
labels={'BB':'Beta-binomial','Four':'Four-state','SVD':'Four-state + SVD'}
write('counts',[line(labels[k],f'{v.wd:.4f}',f'{v.endpoint:.2f}',f'{v.missing:.2f}',f'{v.cell:.2f}')
                for k,v in means.iterrows()])


# 比较同一训练分层在两个区域面板上的表现，原生留出全量使用。
from regional_summary import summarize
summarize(False)
summarize(True)
regional=pd.read_csv(out/'region_subclass.csv')
fresh=pd.read_csv(out/'fresh_subclass.csv')
initial=pd.read_csv(out/'region_summary.csv')
new=pd.read_csv(out/'fresh_summary.csv')
counts_by_split={'Liu23':3,'Liu21':1,'Tian23':3,'10C':5,'12B':4}
regionrows=[]
contrastrows=[]
pretty.update(NoCop42=pretty["NoCop"],Stat42=pretty["Stat"])
for k,n in counts_by_split.items():
    sub=regional[(regional.split==k)&(regional.method=='Real')]
    ext=fresh[(fresh.split==k)&(fresh.method=='Real')].set_index('subclass')
    assert len(sub)==4*n and len(ext)==n
    if regionrows:regionrows.append(r'\midrule')
    for j,(c,group) in enumerate(sub.groupby('subclass')):
        width=group[~group.thin].set_index('width')
        v=ext.loc[c]
        regionrows.append(line(k if j==0 else '',c.replace('_',r'\_'),
            *[f(x) for x in (width.loc[2].delta,width.loc[4].delta,width.loc[8].delta,
                group[group.thin].delta.iloc[0],width.loc[4].contrast,v.low,v.high,v.contrast)]))
    methods=['Real','N42'] if k!='Liu23' else ['Real','NoCop42','NoCop43','NoCop44',
                                             'Stat42','Stat43','Stat44','N42','N43','N44']
    if contrastrows:contrastrows.append(r'\midrule')
    for j,m in enumerate(methods):
        a=initial[(initial.split==k)&(initial.method==m)&(initial.width==4)&~initial.thin].iloc[0]
        v=new[(new.split==k)&(new.method==m)].iloc[0]
        contrastrows.append(line(k if j==0 else '',pretty[m],
            *[f(x) for x in (a.contrast,v.block,v.independent,v.delta,v.contrast)],
            f'[{v.contrast-v.contrast_hw:.2f}, {v.contrast+v.contrast_hw:.2f}]',
            f(v.fixed_gap),f(v.block_fdr),f(v.ind_fdr)))
write('regional',regionrows)
write('regional_models',contrastrows)

