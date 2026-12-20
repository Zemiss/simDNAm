"""从仓库根目录运行。检查区域注入解析式、真实重复记录、论文表格与 PDF。"""
from pathlib import Path
import ast, os, json
import re
import sys
import subprocess
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import stdtr

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from evaluate.任务二.spike_in import observed_moments, score_spikes, split_groups

# 在小矩阵上逐条与直接构造观测值和 SciPy Welch 检验比较。
tree=ast.parse((here/'power.py').read_text(encoding='utf8'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_method']
exec(compile(tree,'power.py','exec'))
c='test'
fine=False
sources=np.repeat([0,1],110)
x=np.random.default_rng(4).beta(6,6,size=(220,200))
x[:10,::3]=np.nan
x[:,1]=np.nan
x[:,2]=.65
sd=np.full(200,.18)
records=pd.DataFrame(run_method('check',x,sd,0))
for rep in (0,17,39):
    gen=np.random.default_rng([2027,0,rep])
    j=gen.choice(200,10,replace=False)
    s=np.zeros(200,int)
    s[j[::2]],s[j[1::2]]=1,-1
    l,r=split_groups(sources,len(x),gen)
    l,r=gen.permutation(l),gen.permutation(r)
    for n in (20,100):
        for e in (0.,.3,.6,1.):
            a,b=x[l[:n]].copy(),x[r[:n]]
            for k in j:
                if k==1:continue
                edge=float(s[k]>0)
                a[:,k]+=(edge-a[:,k])*(e*sd[k]/abs(edge-np.nanmean(a[:,k])))
            valid=np.arange(200)>=3
            obs=stats.ttest_ind(a[:,valid],b[:,valid],axis=0,nan_policy='omit',equal_var=False)
            p=np.ones(200)
            p[valid]=obs.pvalue
            hit=stats.false_discovery_control(p)<=.05
            truth=s if e else np.zeros_like(s)
            correct=(np.sign(obs.statistic)==truth[valid])&(truth[valid]!=0)&hit[valid]
            v=records[(records.repeat==rep)&(records.n==n)&(records.effect==e)].iloc[0]
            assert (v.calls,v.correct,v.false)==(hit.sum(),correct.sum(),sum(hit&(truth==0)))
raw=Path(os.environ.get('KDD_RESULTS',here/'results'))
files=sorted(raw.glob('*/power.csv.gz'))
assert len(files)==14
records=0
for p in files:
    a=pd.read_csv(p)
    assert not a.duplicated(['method','subclass','n','effect','repeat']).any()
    assert np.allclose(a.fdr,a.false/a.calls.clip(lower=1))
    assert (a.correct+a.false<=a.calls).all()
    assert a.query('effect==0').power.isna().all()
    pos=a[a.effect>0]
    assert np.allclose(pos.correct/200,pos.power)
    records+=len(a)
    assert a.valid.between(3997,4000).all()
    expected=100 if p.parent.name.endswith('_fine') else 40
    assert a.groupby(['method','subclass','n','effect']).size().eq(expected).all()
# 用不同实现复算细网格的每条曲线。未跨过阈值的边界点不插值。
print(f'逐次记录 {records:,} 行，包含复跑、置换和抽样对照。')
crossings=pd.read_csv(here/'summary/fine_crossing.csv')
for split,key in [('Liu2023-cell','Liu23'),('Liu2023-10C_190411','10C'),('Liu2023-12B_190314','12B')]:
    data=pd.read_csv(raw/(split+'_fine')/'power.csv.gz')
    assert data.effect.eq(.6).all()
    subset=crossings[crossings.split==key].set_index('method')
    assert set(data.method)==set(subset.index)
    for name,g in data.groupby('method'):
        y=g.groupby('n').power.mean()
        row=subset.loc[name]
        assert np.all(np.diff(y)>0)
        if y.iloc[0]>=.8 or y.iloc[-1]<.8:
            assert pd.isna(row.n80)
        else:
            assert np.isclose(row.n80,np.interp(.8,y,y.index))
            assert np.isclose(row.bias,row.n80-subset.loc['Real','n80'])
            if row.paired==2000:assert row.lo<=row.hi
for p in raw.glob('*/metrics.csv'):
    a=pd.read_csv(p)
    assert not a.isna().any().any()
    if 'A2' not in a:continue
    profile=json.loads((p.parent/'distance.json').read_text(encoding='utf8'))['分层结果']
    def curve(method):
        return np.array([v['各层平均 Pearson'] for v in profile if v['方法']==method])
    marginal=pd.read_csv(p.parent/'marginal.csv')
    assert marginal.groupby('subclass').shared.nunique().eq(1).all()
    for v in a.itertuples():
        by_group=marginal[marginal.method==v.method]
        for name in ('common','wd'):
            assert np.isclose(np.average(by_group[name],weights=by_group.n),getattr(v,name))
        diff=curve(v.method)-curve('真实留出')
        assert np.isclose(abs(diff).mean(),v.raw)
        assert np.isclose(abs(diff[:,:5]-diff[:,5:]).mean(),v.A2)
        assert 1<=v.mix<=2
# 三个计数实验共享同一划分，复算分组指标和论文汇总。
counts=[]
protocol=None
for seed in (42,43,44):
    base=raw/f'counts_{seed}'
    meta=json.loads((base/'protocol.json').read_text(encoding='utf8'))
    if protocol is None:protocol=meta
    assert protocol==meta and meta['coarse']==11
    groups=pd.read_csv(base/'groups.csv')
    scores=pd.read_csv(base/'metrics.csv')
    assert set(scores.method)=={'BB','Four','SVD'} and len(scores)==3
    for v in scores.itertuples():
        g=groups[groups.method==v.method]
        assert v.seed==seed and (v.fit,v.validation,v.target)==(7721,858,2147)
        assert g.group.nunique()==len(g)==11 and g.n.sum()==v.target
        assert g.support.between(1,2500).all()
        for key in ('wd','cell'):
            assert np.isclose(np.average(g[key],weights=g.n),getattr(v,key))
    counts.append(scores)
means=pd.concat(counts).groupby('method')[['wd','endpoint','missing','cell']].mean()
saved=pd.read_csv(here/'summary/counts.csv',index_col='method').sort_index()
pd.testing.assert_frame_equal(means,saved)
from check_regional import check_regional
check_regional()
for prefix,dirname,repeats in [('region_','regional_',400),('fresh_','fresh_',1600)]:
    grouped=pd.read_csv(here/'summary'/(prefix+'cycles.csv.gz'))
    assert grouped.groupby(['split','method','subclass','width','thin']).size().eq(repeats//20).all()
    assert np.allclose(grouped.contrast,grouped.high-grouped.low)
    assert np.allclose(grouped.delta,grouped.independent-grouped.block)
    frame=pd.read_csv(here/'summary'/(prefix+'summary.csv'))
    assert len(frame)==(72 if repeats==400 else 18)
    raw_files=list(raw.glob(dirname+'*/trials.csv.gz'))
    assert len(raw_files)==8
    print(f'{prefix} 共 {len(grouped)*20*3:,} 行，已检验分层效应与各区组重复次数。')
# 用原始面板协变量和逐位置平均值，独立重建区组回归系数的均值。
from scipy.stats import t as student
summary=here/'summary'
loci=pd.read_csv(summary/'fresh_loci.csv.gz')
original=pd.read_csv(summary/'fresh_summary.csv')
for split,short in [('Liu2023-cell','Liu23'),('Liu2021','Liu21'),('Tian2023','Tian23'),
                    ('Liu2023-10C_190411','10C'),('Liu2023-12B_190314','12B')]:
    panel=pd.read_csv(raw/('fresh_'+split+'_atlas')/'anchors.csv.gz')
    merged=panel.merge(loci[(loci.split==short)&(loci.method=='Real')][['window','subclass','delta']],
                       on=['subclass','window'],validate='one_to_one')
    assert len(panel)==len(merged)
    adjusted=[]
    for _,g in merged.groupby('subclass'):
        v=g[['sd','coverage','eligible','mean','swappable']].to_numpy()
        controls=np.column_stack([np.ones(len(v)),g.level==1,v,v**2])
        high=(g.level==2).to_numpy().astype(float)
        res=high-controls@np.linalg.lstsq(controls,high,rcond=None)[0]
        adjusted.append(res@g.delta/(res@res))
    assert np.isclose(np.mean(adjusted),original.query('split==@short and method=="Real"').adjusted.item())
trials=grouped.query("split=='Liu23'").groupby(['cycle','method']).contrast.mean().unstack()
for v in pd.read_csv(summary/'fresh_pairs.csv').itertuples():
    d=trials['N'+str(v.seed)]-trials[v.reference]
    bounds=student.interval(.99,len(d)-1,loc=d.mean(),scale=d.sem())
    np.testing.assert_allclose([v.lo,v.hi],bounds)
print('区域协变量敏感性与逐种子配对区间核验通过。')
doc=root/'KDD'
tex='\n'.join(p.read_text(encoding='utf8') for p in doc.glob('*.tex'))
keys=set(','.join(re.findall(r'\\cite\{([^}]+)\}',tex)).split(','))
assert keys==set(re.findall(r'@\w+\{([^,]+),',(doc/'references.bib').read_text(encoding='utf8')))
if (doc/'main.pdf').exists():
    pdf=subprocess.check_output(['pdftotext','-layout',str(doc/'main.pdf'),'-']).decode('utf8')
    pages=pdf.split('\f')
    i=next(i for i,v in enumerate(pages) if 'References' in v)
    assert i<=8 and 'Conclusion' in ''.join(pages[:i]) and 'Limitations and Ethical Considerations' in ''.join(pages[:i])
    assert '??' not in pdf
    for kind,count in [('Table',13),('Figure',5)]:
        for n in range(1,count+1):
            assert len(re.findall(rf'{kind}\s*{n}:',pdf))==1,(kind,n)
    print(f'正文 {i} 页，引用 {len(keys)} 条，已查所有图表标题。')
print('解析注入、Welch 检验、功效、FDR、细网格阈值、边际、距离分层、计数面板与引文检查通过。')