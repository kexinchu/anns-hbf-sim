"""Scientific plots of the registered grid. The physical link and useful payload are distinct."""
from pathlib import Path
import csv,sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
for weight in ('Regular','Bold'):
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc')
e=Path(__file__).resolve().parents[1]
def read(name):
    with (e/'analysis'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
navy,teal,amber,red='#24476B','#007D70','#D68525','#B55346'
ink,gray,line='#142F44','#536C7A','#DAE3E7'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.7,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
fig=plt.figure(figsize=(13.4,9.1))
fig.text(.071,.936,'按到达分组消除了 B64 的等页时间，吞吐仍低于按段排空',fontsize=19.3,fontweight='bold')
fig.text(.071,.894,'LAION 30M   /   单副本 SPANN p35   /   Recall@10  95.068%   /   H200 + HBF 模拟   /   7 GiB   /   W2   /   平均延迟 ≤ 10 ms',fontsize=11.7,color=gray)
fig.legend(handles=[Line2D([0],[0],marker=m,color=c,label=l,lw=2.3) for l,m,c in [('B48','o',navy),('B64','s',teal)]],
           loc='upper right',bbox_to_anchor=(.965,.872),ncol=2,frameon=False,columnspacing=2)
ax=[fig.add_axes(z) for z in [[.091,.572,.367,.226],[.575,.572,.367,.226],[.125,.161,.334,.235],[.594,.161,.348,.235]]]
for a,title in zip(ax,['A    按到达分组时，大组吞吐更高','B    页池超过 3 至 5 GiB 后收益趋平','C    B64 每批时间变化（µs）','D    B64 整页回传与有效向量（GB/s）']):
    a.set_title(title,loc='left',fontsize=12.7,pad=12,fontweight='bold')
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(length=0,pad=5);a.set_axisbelow(True)
for a in ax[:2]:
    a.set_ylim(8500,26100);a.set_yticks([10000,15000,20000,25000])
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));a.set_ylabel('QPS')
    a.grid(axis='y',color=line,lw=.8)
for b,m,c in [(48,'o',navy),(64,'s',teal)]:
    for i,name in enumerate(['by_grain','by_pool']):
        v=[r for r in read(name) if int(float(r['b']))==b and r['mode']=='arrival']
        x=np.arange(len(v)) if not i else [float(r['pool_mib'])/1024 for r in v]
        y=[float(r['qps']) for r in v]
        ax[i].plot(x,y,marker=m,c=c,lw=2.25,ms=5)
        ax[i].axhline({48:19954.18,64:25106.3}[b],lw=1.3,color=c,ls='--',alpha=.65)
ax[0].set_xticks(range(6),['128','256','512','1024','1536','2048'])
ax[0].set_xlabel('消费粒度（MiB），各自选达标的最快页池')
ax[1].set_xticks([.5,1,2,3,4,5,5.75],['0.5','1','2','3','4','5','5.75'])
ax[1].set_xlabel('共享页池（GiB），各自选达标的最快粒度')
r=next(r for r in read('deltas') if int(r['b'])==64 and r['mode']=='arrival')
v=[-float(r['saved_idle_us']),float(r['added_contention_us']),float(r['added_overhead_us']),-float(r['net_us'])]
ax[2].axvline(0,color=gray,lw=.8);ax[2].barh([3,2,1,0],v,color=[teal,amber,amber,navy],height=.54)
ax[2].set_yticks([3,2,1,0],['直接等页','HBM 争用','增量开销','合计'])
ax[2].set_xlim(-40,177);ax[2].set_xticks([0,50,100,150])
for y,n in zip([3,2,1,0],v):ax[2].text(n+3 if n>=0 else 3,y,f'{n:+.1f}',va='center',color=ink,fontweight='bold')
r=read('ceilings')[1]
for j,(w,u) in enumerate([('actual_wire','actual_useful'),('free_gpu_wire','free_gpu_useful'),('all_ready_wire','all_ready_useful'),('receive_wire','receive_useful')]):
    x,y=float(r[w]),float(r[u]);a=ax[3]
    a.barh(j,x,height=.57,color='#D7E4ED');a.barh(j,y,height=.57,color=teal)
    a.text(y-42,j,f'{y:,.0f}',ha='right',va='center',color='white',fontweight='bold')
    a.text(x+40,j,f'{x:,.0f}',va='center',color=ink)
ax[3].set_yticks(range(4),['到达分组','仅 GPU 基础工作','预知全部页','接收上限'])
ax[3].set_xlim(0,3500);ax[3].set_xticks([0,1000,2000,3000])
fig.text(.071,.075,'A、B 实线为按落位顺序分组，虚线为上一轮按段排空的最佳值。C 比较两种方法各自在主网格的达标最优点。',color=gray,fontsize=10.1)
fig.text(.071,.043,'D 浅色为实际传输的整页字节，绿色为批内去重的向量字节。三个上限分别独立计算。各批次的 GPU 原始计时分轮获取。',color=gray,fontsize=10.1)
for ext in ('png','pdf'):fig.savefig(e/'figures'/('continuous.'+ext),dpi=170)
