"""区域方差分解、条件置换和配对的有界区域检验。"""
import numpy as np
from numba import njit
from scipy.special import stdtr
from scipy.stats import false_discovery_control

@njit
def groups(x, source):
    """一行一个细胞，按来源和观测模式计数排序，排除测量不足一半的行。"""
    n,b=x.shape
    bins=np.zeros((source.max()+1)*(1<<b)+1,np.int64)
    codes=np.full(n,-1,np.int64)
    for i in range(n):
        k=mask=0
        for j in range(b):
            if np.isfinite(x[i,j]):
                k+=1
                mask+=1<<j
        if k>=b//2:
            codes[i]=(source[i]<<b)+mask
            bins[codes[i]+1]+=1
    pos=bins.cumsum()
    order=np.empty(pos[-1],np.int64)
    edges=pos[np.flatnonzero(bins)]
    for i in range(n):
        if codes[i]>=0:
            order[pos[codes[i]]]=i
            pos[codes[i]]+=1
    return order,edges

@njit
def metrics(data, source):
    """输出每个锚点的训练量及实际可交换比例，末列为独立置换期望去除的方差占比。"""
    m,n,b=data.shape
    result=np.empty((m,6))
    for t in range(m):
        x=data[t]
        order,edges=groups(x,source)
        total=square=removed=swappable=0.
        lo=0
        for hi in edges:
            s=ss=sum_columns=0.
            k=0
            if hi-lo>1:swappable+=hi-lo
            for j in range(b):
                if not np.isfinite(x[order[lo],j]):continue
                k+=1
                u=v=0.
                for i in order[lo:hi]:
                    a=x[i,j]
                    u+=a
                    v+=a*a
                sum_columns+=v-u*u/(hi-lo)
            for i in order[lo:hi]:
                y=0.
                for j in range(b):
                    if np.isfinite(x[i,j]):y+=x[i,j]
                y/=k
                s+=y
                ss+=y*y
            removed+=ss-s*s/(hi-lo)-sum_columns/(k*k)
            total+=s
            square+=ss
            lo=hi
        h=len(order)
        den=square-total*total/max(h,1)
        result[t,0]=h/n
        result[t,1]=total/max(h,1)
        result[t,2]=np.sqrt(max(den,0.)/max(1,h-1))
        result[t,3]=np.isfinite(x).mean()
        result[t,4]=swappable/max(1,h)
        result[t,5]=removed/den if den>1e-12 else np.nan
    return result

@njit
def paired(data,source,seed):
    """整段和逐列置换共享第一列的排列。每个锚点独立抽样。"""
    np.random.seed(seed)
    m,n,b=data.shape
    out=np.full((3,n,m),np.nan)
    for t in range(m):
        x=data[t]
        order,edges=groups(x,source)
        lo=0
        for hi in edges:
            k=0
            for j in range(b):
                if np.isfinite(x[order[lo],j]):k+=1
            inds=order[lo:hi]
            for i in inds:
                y=0.
                for j in range(b):
                    if np.isfinite(x[i,j]):y+=x[i,j]
                out[0,i,t]=y/k
                out[2,i,t]=0.
            perm=inds.copy()
            first=True
            for j in range(b):
                if not np.isfinite(x[order[lo],j]):continue
                np.random.shuffle(perm)
                for a,i in enumerate(inds):
                    if first:out[1,i,t]=out[0,perm[a],t]
                    out[2,i,t]+=x[perm[a],j]/k
                first=False
            lo=hi
    return out

@njit
def moments(y,ids):
    r,_,m=y.shape
    n=np.zeros((r,m))
    mu=np.zeros_like(n)
    v=np.zeros_like(n)
    for a in range(r):
        for i in ids:
            for j in range(m):
                x=y[a,i,j]
                if np.isfinite(x):
                    n[a,j]+=1
                    d=x-mu[a,j]
                    mu[a,j]+=d/n[a,j]
                    v[a,j]+=d*(x-mu[a,j])
    return n,mu,v/np.maximum(n-1,1)

def detect(y,left,right,sign,scale):
    n,m,v=moments(y,left)
    k,u,w=moments(y,right)
    # 第一行原样本、第二行整块、第三行独立。零效应与注入复用同一分组。
    room=np.where(sign>0,1-m,m)
    shift=.6*scale*sign
    feasible=room>=abs(shift)
    lam=np.divide(abs(shift),room,out=np.zeros_like(m),where=(room>0)&feasible)
    delta=m-u
    with np.errstate(divide='ignore',invalid='ignore'):
        a,b=v/n,w/k
        d=np.vstack((delta,delta+shift))
        a=np.vstack((a,a*(1-lam)**2))
        b=np.tile(b,(2,1))
        df=(a+b)**2/(a*a/(np.tile(n,(2,1))-1)+b*b/(np.tile(k,(2,1))-1))
        p=2*stdtr(df,-abs(d)/np.sqrt(a+b))
    valid=np.isfinite(p)&np.tile((n>=10)&(k>=10),(2,1))
    valid[3:]&=feasible
    p[~valid]=1
    hit=false_discovery_control(p,axis=1)<=.05
    direction=np.sign(d[3:])==sign
    correct=hit[3:]&direction&(sign!=0)
    fixed=(p[3:]<=.001)&direction&(sign!=0)
    return correct,fixed,hit[:3].sum(1),hit[3:].sum(1),hit[3:,sign==0].sum(1),valid[3:]
