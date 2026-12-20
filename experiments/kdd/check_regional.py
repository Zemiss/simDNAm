"""独立验证有限样本方差恒等式、置换约束与有界注入实现。"""
import itertools
import numpy as np
from scipy import stats
from regional_metric import paired,metrics,detect

def check_regional():
    # 有缺失、分层、单元素层和无效行，枚举所有可行的逐列排列。
    x=np.array([[.1,.2],[.3,.6],[.9,.7],[np.nan,.8],[np.nan,.3],
                [.4,.1],[.8,.6],[.5,np.nan],[np.nan,np.nan]])
    s=np.array([0,0,0,0,0,1,1,1,1])
    a=x[None].copy()
    v=metrics(a,s)[0]
    y=np.nanmean(x[:-1],axis=1)
    trials=[]
    for u,w in itertools.product(itertools.permutations([0,1,2]),itertools.permutations([5,6])):
        z=x.copy()
        z[:3,1]=x[list(u),1]
        z[5:7,1]=x[list(w),1]
        trials.append(np.nanmean(z[:-1],axis=1).var())
    np.testing.assert_allclose(v[[0,1,2,4,5]],[8/9,y.mean(),y.std(ddof=1),7/8,1-np.mean(trials)/y.var()])
    for seed in range(20):
        original,whole,independent=paired(a,s,seed)[:,:,0]
        assert np.array_equal(np.isnan(original),np.isnan(independent))
        for ids in (slice(0,3),slice(3,5),slice(5,7),slice(7,8)):
            np.testing.assert_allclose(np.sort(whole[ids]),np.sort(original[ids]))
            np.testing.assert_allclose(independent[ids].sum(),original[ids].sum())
        assert np.isclose(trials,np.var(independent[:-1])).any()
    # 分别对三个样本矩阵显式改变处理组。以 SciPy 的两侧检验和 BH 复算。
    rng=np.random.default_rng(37)
    q=rng.uniform(.05,.95,(3,80,160))
    q[:,:5,::4]=np.nan
    q[:,:34,6]=np.nan
    signs=np.tile([1,-1,0,0],40)
    scale=np.repeat(.33,160)
    scale[0]=1.8
    left,right=np.arange(40),np.arange(40,80)
    correct,fixed,null,calls,false,usable=detect(q,left,right,signs,scale)
    for k,z in enumerate(q):
        u=z[:40].copy()
        ok=(np.isfinite(u).sum(0)>=10)
        base=stats.ttest_ind(u,z[40:],equal_var=False,nan_policy='omit')
        assert (stats.false_discovery_control(np.where(ok,base.pvalue,1))<=.05).sum()==null[k]
        for j in np.flatnonzero(signs):
            edge=float(signs[j]>0)
            weight=.6*scale[j]/abs(edge-np.nanmean(u[:,j]))
            if weight>1:ok[j]=False
            else:u[:,j]+=weight*(edge-u[:,j])
        test=stats.ttest_ind(u,z[40:],equal_var=False,nan_policy='omit')
        p=np.where(ok,test.pvalue,1)
        hit=stats.false_discovery_control(p)<=.05
        agree=(np.sign(test.statistic)==signs)&(signs!=0)
        assert calls[k]==hit.sum() and false[k]==hit[signs==0].sum()
        assert np.array_equal(correct[k],hit&agree) and np.array_equal(fixed[k],(p<=.001)&agree)
        assert np.array_equal(ok,usable[k])
    print('区域方差分解枚举、配对置换、显式注入与 Welch/BH 检验通过。')

if __name__=='__main__':check_regional()
