"""用汇总 CSV 和独立细网格原始重复绘制矢量图。"""
from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
raw=Path(os.environ.get('KDD_RESULTS',root/'results'))
dest=root.parents[1]/'KDD'/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
    'axes.edgecolor':'#8897a4','xtick.major.size':2,'ytick.major.size':2,
    'axes.labelcolor':'#223448','text.color':'#182735','xtick.color':'#36495b','ytick.color':'#36495b'})
style={'Real':('#15293c','o','-'),'ZOIB+M':('#bb4b23','s','--'),'Statistical copula':('#008579','^','-.'),
       'simDNAm':('#325cb1','D','-'),'DiT':('#894992','v',':'),'Real split':('#8594a1','x',':')}
def draw(ax,x,y,label):
    c,m,l=style[label]
    ax.plot(x,y,color=c,ls=l,lw=1.25,marker=m,ms=3.0,mew=.85,mfc=c if label=='Real' else 'white',label=label)
def legend(fig,labels):
    handles=[Line2D([],[],color=style[k][0],marker=style[k][1],ls=style[k][2],lw=1.3,ms=3.5,
                    mfc=style[k][0] if k=='Real' else 'white',label=k) for k in labels]
    fig.legend(handles=handles,ncol=len(labels),loc='upper center',frameon=False,handlelength=2.5,columnspacing=1.8)
def panel(a,title):
    a.set_title(title,loc='left',fontsize=8.1,fontweight='bold',pad=6)
    a.grid(axis='y',lw=.4,color='#dbe2e7')
    a.set_axisbelow(True)

curves=pd.read_csv(root/'summary/curves.csv')
fig,axes=plt.subplots(1,4,figsize=(7.05,2.36))
fig.subplots_adjust(left=.075,right=.986,bottom=.22,top=.72,wspace=.32)
fine=[]
for i,(a,label,split) in enumerate(zip(axes,['a   Cell holdout','b   Cell holdout','c   Sample 10C','d   Sample 12B'],
    [None,'Liu2023-cell','Liu2023-10C_190411','Liu2023-12B_190314'])):
    if i:
        frame=pd.read_csv(raw/(split+'_fine')/'power.csv.gz')
        assert frame.groupby(['method','subclass','n']).size().eq(100).all()
        fine.append(frame.groupby(['method','subclass','n'],as_index=False)[['power','fdr']].mean().assign(split=split))
    else:
        frame=curves.query("split=='Liu23' and effect==0.6")
    frame=frame.copy()
    frame.method=frame.method.replace({'N42':'simDNAm','N43':'simDNAm','N44':'simDNAm',
        'Stat':'Statistical copula','Stat43':'Statistical copula','Stat44':'Statistical copula','ZOIBM':'ZOIB+M'})
    panel(a,label)
    a.axhline(80,color='#74818b',lw=.8,ls=(0,(2,2)))
    for key in ['ZOIB+M','Statistical copula','DiT','simDNAm','Real']:
        g=frame[frame.method==key].groupby('n').power.mean()*100
        if len(g):draw(a,g.index,g,key)
    a.set_xticks(sorted(frame.n.unique()))
    a.set_ylim((65,95) if i else (0,100))
    a.set_yticks([70,80,90] if i else [0,20,40,60,80,100])
    if not i:a.set_ylabel('Directional power (%)')
    a.set_xlabel('Cells per group')
legend(fig,['Real','ZOIB+M','Statistical copula','simDNAm','DiT'])
fig.savefig(dest/'power.pdf')
pd.concat(fine).to_csv(root/'summary/fine.csv',index=False)

d=pd.read_csv(root/'summary/distance.csv')
fig,axes=plt.subplots(1,3,figsize=(7.05,2.38),sharey=True)
fig.subplots_adjust(left=.09,right=.984,bottom=.255,top=.735,wspace=.18)
for i,(a,k,label) in enumerate(zip(axes,['Liu23','Liu21','Tian23'],['a   Liu2023','b   Liu2021','c   Tian2023'])):
    panel(a,label)
    for tag,name in [('独立真实分样','Real split'),('ZOIBM','ZOIB+M'),('sim','simDNAm'),('真实留出','Real')]:
        z=d[(d.split==k)&(d.method==tag)].iloc[:,3:].mean().to_numpy()*1000
        draw(a,np.arange(6),z,name)
    a.set_xticks(range(6),['10','20–50','60–100','110–500','510–2k','5k–10k'],rotation=29,ha='right',fontsize=6.5)
    if not i:a.set_ylabel('Mean Pearson r (×10⁻³)')
    a.axhline(0,color='#8594a1',lw=.6)
legend(fig,['Real','Real split','ZOIB+M','simDNAm'])
fig.savefig(dest/'spatial.pdf')
# 真实和生成细胞均对各自未打乱矩阵作差，点表示独立置换。
pat=pd.read_csv(root/'summary/pattern.csv')
fig,ax=plt.subplots(figsize=(3.35,2.20))
fig.subplots_adjust(left=.39,right=.96,top=.93,bottom=.22)
order=[('Liu23','Real','Cells / real'),('Liu23','NoCop','Neural only'),('Liu23','Stat','Stat. copula'),
       ('Liu23','N42','simDNAm'),('10C','Real','10C / real'),('10C','N42','simDNAm'),
       ('12B','Real','12B / real'),('12B','N42','simDNAm')]
ax.axvline(0,color='#96a2ae',lw=.65)
ax.grid(axis='x',color='#e1e7eb',lw=.45)
for y,(split,key,name) in enumerate(order):
    vals=pat[(pat.split==split)&(pat.method==key)]['shift'].to_numpy()
    if split=='Liu23' and key!='Real':
        prefix='N' if key=='N42' else key
        vals=pat[(pat.split==split)&pat.method.isin([key,prefix+'43',prefix+'44'])].groupby('method')['shift'].mean().to_numpy()
    col={'Real':'#15293c','N42':'#325cb1','Stat':'#008579','NoCop':'#bb4b23'}[key]
    ax.plot([0,vals.mean()],[y,y],color=col,lw=1.3)
    ax.scatter(vals,y+np.array([-.15,0,.15]),s=10,edgecolors=col,facecolors='white',lw=.7,zorder=4)
    ax.text(3.23,y,f'{vals.mean():.2f}',va='center',ha='left',color=col,fontsize=7.2)
for y in (3.5,5.5):ax.axhline(y,color='#c4ced6',lw=.45)
ax.set_xlim(-.62,3.97)
ax.set_ylim(7.6,-.6)
ax.spines['left'].set_visible(False)
ax.set_yticks(range(8),[row[2] for row in order])
ax.tick_params(axis='y',length=0)
ax.set_xticks([0,1,2,3])
ax.set_xlabel('Power change after permutation (pp)')
fig.savefig(dest/'intervention.pdf')

# 三个面板共用划分顺序，第三幅的横轴为高、低分组的差中差。
survey=pd.read_csv(root/'summary/region_summary.csv')
new=pd.read_csv(root/'summary/fresh_summary.csv')
names=['Liu23','Liu21','Tian23','10C','12B']
labels=['Liu2023','Liu2021','Tian2023','10C','12B']
fig,axes=plt.subplots(1,3,figsize=(7.06,2.13),gridspec_kw={'width_ratios':[1,1,1.12]})
fig.subplots_adjust(left=.105,right=.987,bottom=.235,top=.728,wspace=.17)
def dot(ax,y,x,ci,c,sym):
    ax.errorbar(x,y,xerr=ci,color=c,fmt=sym,ms=3.2,mew=.75,mfc='white' if sym!='o' else c,
                lw=.9,capsize=1.35,clip_on=False)
navy,orange,blue,teal='#142d46','#bd4e16','#2e61b8','#008274'
for ii,(ax,title) in enumerate(zip(axes,['a   Region length','b   Observation loss','c   New 40-kb regions'])):
    ax.set_title(title,loc='left',fontsize=8.0,fontweight='bold',pad=24)
    ax.set_yticks(range(5),labels if ii==0 else ['']*5)
    ax.set_ylim(4.5,-.5)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.axvline(0,color='#8997a9',lw=.65,zorder=0)
    for y in (.5,1.5,2.5,3.5):
        ax.axhline(y,color='#d4dde8' if y!=2.5 else '#96a5b6',lw=.55,zorder=0)
    ax.set_xlabel('Power change (pp)' if ii<2 else 'High − low change (pp)')
    markers=[(teal,'s','20 kb'),(navy,'o','40 kb'),(blue,'^','80 kb')] if ii==0 else (
        [(navy,'o','Intact'),(orange,'D','25% masked')] if ii==1 else [(navy,'o','Real'),(blue,'D','simDNAm')])
    handles=[Line2D([],[],ls='',color=c,marker=m,ms=3.7,mew=.85,mfc=c if m=='o' else 'white',label=t)
             for c,m,t in markers]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.005),ncol=len(markers),
              handlelength=.7,columnspacing=.9,borderaxespad=0,fontsize=6.7,frameon=False)
    for j,name in enumerate(names):
        a=survey[(survey.split==name)&(survey.method=='Real')]
        if ii==0:
            for n,(c,m,_) in enumerate(markers):
                v=a[(a.width==2**(n+1))&~a.thin].iloc[0]
                dot(ax,j+.222*(n-1),v.delta,v.delta_hw,c,m)
        elif ii==1:
            for n,(c,m,_) in enumerate(markers):
                v=a[(a.width==4)&(a.thin==bool(n))].iloc[0]
                dot(ax,j+.30*(n-.5),v.delta,v.delta_hw,c,m)
        else:
            z=new[new.split==name]
            v=z[z.method=='Real'].iloc[0]
            dot(ax,j-.145,v.contrast,v.contrast_hw,navy,'o')
            vals=z[z.method.isin(['N42','N43','N44'])].contrast.values
            for y,q in zip(np.linspace(.065,.255,3) if len(vals)==3 else [.145],vals):
                dot(ax,j+y,q,None,blue,'D')
axes[0].set_xlim(-1.45,6.15)
axes[1].set_xlim(-1.08,3.75)
axes[0].set_xticks([0,2,4,6])
axes[1].set_xticks([-1,0,1,2,3])
fig.savefig(dest/'regional.pdf')

