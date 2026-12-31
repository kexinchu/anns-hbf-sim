"""Shared physical-page screening, ordinary cohort and full paired costs."""
from pathlib import Path
import csv,sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
for w in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
e=Path(__file__).resolve().parents[1]
def read(f):return list(csv.DictReader((e/'analysis'/f).open()))
s={r['mode']:r for r in read('sweep.csv')}
sel={(r['mode'],r['cohort']):r for r in read('selectivity.csv')}
q={r['mode']:r for r in read('attribution.csv')}
navy,teal,orange,blue='#173B55','#00786D','#C56629','#4E7699'
ink,gray,line='#122E40','#506879','#DBE6EA'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
    'text.color':ink,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
fig=plt.figure(figsize=(13.7,8.35))
fig.text(.056,.922,'普通查询合计最多少读 0.22% 的页，判定开销超过收益',fontsize=21,fontweight='bold')
fig.text(.057,.865,'LAION 30M   /   SPANN p35 单副本   /   B64、W2   /   7 GiB   /   Recall@10 95.068%   /   每遍平均延迟 ≤ 10 ms',fontsize=12,color=gray)
ax=[fig.add_axes(r) for r in [[.086,.563,.385,.195],[.577,.563,.378,.195],[.086,.185,.385,.20],[.577,.185,.378,.20]]]
for a,t in zip(ax,['A   普通查询单独合并后，平均少读的页数','B   全量批次中，每条输入分摊的省页数','C   完整计费的吞吐量（QPS）','D   实际有效向量带宽（GB/s）']):
    a.set_title(t,loc='left',fontsize=13,fontweight='bold',pad=16)
    a.grid(axis='y',lw=.75,color=line);a.set_axisbelow(True)
    a.tick_params(axis='both',length=0,pad=5)
    for k in ('top','left','right'):a.spines[k].set_visible(False)
m=['box','fine']
l=['页区间','四行压缩码']
x=np.arange(2)
y=np.array([float(sel[k,'ordinary']['saved_q']) for k in m])
ax[0].bar(x,y,width=.46,color=teal)
ax[0].set(xticks=x,xticklabels=l,ylim=(0,45),xlim=(-.6,1.6))
for i,k in enumerate(m):
    ax[0].text(i,y[i]+1.1,'%.2f 页（%.3f%%）'%(y[i],float(sel[k,'ordinary']['saved_pct'])),ha='center',size=10.7,weight='bold')
u=np.array([float(q[k]['ordinary_q']) for k in m]);z=np.array([float(q[k]['zero_q']) for k in m])
ax[1].bar(x,u,width=.49,color=teal,label='先剪普通查询')
ax[1].bar(x,z,width=.49,color=orange,bottom=u,label='再剪零阈值记录')
ax[1].set(xticks=x,xticklabels=l,ylim=(0,74),xlim=(-.6,1.6))
ax[1].legend(loc='upper left',fontsize=9.5,handlelength=1.0,frameon=False,borderpad=.1)
for i in x:
    ax[1].text(i,u[i]+z[i]+1,'%.2f'%(u[i]+z[i]),ha='center',weight='bold')
    ax[1].text(i,u[i]+z[i]/2,'%.2f'%z[i],ha='center',va='center',color='white',weight='bold')
    if u[i]>8:ax[1].text(i,u[i]/2,'%.2f'%u[i],ha='center',va='center',color='white',weight='bold')
    else:ax[1].text(i+.30,u[i]/2,'%.2f'%u[i],ha='left',va='center',color=teal,weight='bold')
m=['base','owners']+m;l=['仅并行分段','只建归属']+l
for i,(k,lim,fmt) in enumerate([('qps',41400,',.0f'),('useful_gbs',1420,',.1f')]):
    a=ax[i+2];v=[float(s[t][k]) for t in m]
    a.bar(range(4),v,width=.61,color=[navy,blue,teal,teal])
    a.set(xticks=np.arange(4),xticklabels=l,ylim=(0,lim),xlim=(-.57,3.57))
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    for j,n in enumerate(v):a.text(j,max(n,1006 if i else 0)+lim*.03,format(n,fmt),ha='center',fontsize=10.8,weight='bold')
    if i==1:a.axhline(1000,color=orange,ls='--',lw=1.2,alpha=.8,zorder=1)
fig.text(.056,.076,'A  每遍 1,022 条普通记录，按批合并物理页。B–D  保留原批次和全部 1,024 条记录，含同一零阈值向量的两条记录。',color=gray,fontsize=10.7)
fig.text(.056,.036,'C–D  RTX 4060 Laptop 计时，H200 + HBF 条件模拟。有效带宽只计每批保留的不同向量，虚线为 1 TB/s。',color=gray,fontsize=10.7)
for ext in ('pdf','png'):fig.savefig(e/'figures'/('shared.'+ext),dpi=170)
