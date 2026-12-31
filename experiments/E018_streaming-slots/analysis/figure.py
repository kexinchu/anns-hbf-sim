"""End-to-end throughput, SLO and asynchronous credit accounting."""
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
def read(stem,b):
    with (e/'analysis'/(stem+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if int(r['b'])==b]
navy,teal,amber,red='#233F64','#007D70','#D48626','#B44846'
ink,gray,line='#132E43','#506777','#DAE3E7'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.7,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
fig=plt.figure(figsize=(13.2,8.8))
fig.text(.065,.936,'共享页槽让两档都能放下，流式精排的收益随批大小变化',fontsize=19.5,fontweight='bold')
fig.text(.065,.891,'LAION 30M   /   单副本 SPANN p35   /   Recall@10  95.068%   /   H200 + HBF 模拟   /   7 GiB 显存   /   平均延迟 ≤ 10 ms',fontsize=11.7,color=gray)
fig.legend(handles=[Line2D([0],[0],marker=m,color=c,label=l,lw=2.3) for l,m,c in [('B48  边界轮','o',navy),('B64  等比轮','s',teal)]],
           loc='upper right',bbox_to_anchor=(.965,.866),ncol=2,frameon=False,columnspacing=2)
ax=[fig.add_axes(z) for z in [[.086,.557,.375,.235],[.565,.557,.375,.235],[.086,.165,.375,.235],[.565,.165,.375,.235]]]
for a,title in zip(ax,['A     共享池容量上限与吞吐','B     段大小与吞吐','C     在途批数与响应时间','D     流式精排每批省下的时间']):
    a.set_title(title,loc='left',fontsize=12.7,pad=11,fontweight='bold')
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(length=0,pad=5)
    a.grid(axis='y',color=line,lw=.8);a.set_axisbelow(True)
for a in ax[:2]:
    a.set_ylim(7500,27500);a.set_yticks([10000,15000,20000,25000])
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.set_ylabel('QPS')
ax[0].set_xticks([.5,1,2,3,4,5,6])
ax[0].set_xlabel('总页池上限（GiB），W2 下选择最佳段大小')
ax[1].set_xticks(range(6),['128','256','512','1024','1536','2048'])
ax[1].set_xlabel('每段大小（MiB），W2 下选择最佳槽数')
ax[2].set(ylim=(0,15.3),xticks=[1,2,3,4,6],yticks=[0,5,10,15],ylabel='平均延迟（ms）',xlabel='在途批数 W，固定 2 × 2 GiB 页槽')
ax[2].axhline(10,ls='--',lw=1.2,color=red);ax[2].text(1,10.48,'10 ms 上限',color=red)
for b,m,c in [(48,'o',navy),(64,'s',teal)]:
    r=read('by_pool_limit',b)
    ax[0].plot([float(z['limit_mib'])/1024 for z in r],[float(z['qps']) for z in r],marker=m,ms=5.5,mec='white',mew=.65,lw=2,color=c)
    r=read('by_chunk',b)
    ax[1].plot(range(6),[float(z['qps']) for z in r],marker=m,ms=6.5,mec='white',mew=.7,lw=2,color=c)
    ax[1].annotate(f"{float(r[-1]['qps']):,.0f}",(5,float(r[-1]['qps'])),xytext=(-2,8),textcoords='offset points',color=c,ha='right')
    r=read('windows',b)
    ax[2].plot([int(z['w']) for z in r],[float(z['mean_ms']) for z in r],marker=m,ms=6,mec='white',mew=.6,lw=2,color=c)
    ax[2].plot(6,float(r[-1]['mean_ms']),mfc='white',marker=m,mec=c,ms=6,lw=0,mew=1.4)
    z=read('costs',b)[0]
    vals=[float(z['removed_idle_us']),-float(z['added_contention_us']),-float(z['incremental_us']),float(z['net_saved_us'])]
    xx=np.arange(4)+(-.19 if b==48 else .19)
    ax[3].bar(xx,vals,width=.34,color=c)
    for x,v in zip(xx,vals):
        ax[3].text(x,v+(20 if v>0 else -14),f'{v:+.0f}',ha='center',va='bottom' if v>0 else 'top',color=c,fontsize=10)
ax[3].axhline(0,color='#52677b',lw=.9)
ax[3].set(ylim=(-340,740),yticks=[-200,0,200,400,600],ylabel='每批时间差（µs）')
ax[3].set_xticks(range(4),['减少等页','写回竞争','增量计算和控制','净节省'])
ax[3].set_xlabel('对照为相同 B、W2、4 GiB 页池的整批精排')
fig.text(.065,.072,'B64 从 3 GiB 增至 4 GiB 页池，吞吐仅再增约 0.9%。两档在 W2 后的吞吐均持平，继续增大 W 主要增加排队。',color=ink,fontsize=11)
fig.text(.065,.032,'两个批大小沿用不同采样轮次。GPU 分段核在 RTX 4060 Laptop 校准。HBF 按段排空，共享 HBM 争用计入距离核。',color=gray,fontsize=10)
for ext in ['png','pdf']:fig.savefig(e/'figures'/('slots.'+ext),dpi=150)
