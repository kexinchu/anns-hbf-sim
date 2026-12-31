"""Two grids, one common y-axis, no averaging over the shared anchors."""
from pathlib import Path
import sys,csv
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
e=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]) if len(sys.argv)>1 else e/'analysis'
dst=src if len(sys.argv)>1 else e/'figures'
with (src/'primary.csv').open() as fp:
    rows=[{k:(v if k in ('group','method','mode','status','e016_status') or not v else int(v) if k in ('b','w') else float(v)) for k,v in r.items()} for r in csv.DictReader(fp)]
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink,gray,light='#112D42','#506777','#D8E2E8'
colors=['#20496A','#008875','#C06227']
stack=['#36566D','#759CB3','#0E897B','#E4AB45','#B04C49']
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':light,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
methods=['serial','prefetch','early']; labels=['整批串行','跨批预取','分组路由即发页']
groups=['geometric','boundary']
def best(g,m):
    return max((x for x in rows if x['method']==m and x['group']==g and x['status']=='ok'),key=lambda x:x['qps'])
fig=plt.figure(figsize=(13.7,9.4))
fig.text(.065,.944,'H200 级 GPU 上的检索吞吐与等待时间',fontsize=22,fontweight='bold')
fig.text(.065,.903,'LAION 30M   /   SPANN p35 单副本   /   Recall@10  95.068%   /   显存 7 GiB   /   平均延迟 ≤ 10 ms',fontsize=12,color=gray)
handles=[Line2D([0],[0],color=c,marker=s,lw=2,label=m) for m,c,s in zip(labels,colors,'os^')]
handles+=[Line2D([0],[0],color=gray,mfc='white',mew=1.7,marker='s',lw=0,label='W2 显存超限')]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.51,.85),ncol=4,frameon=False,columnspacing=3)
for i,(g,sub) in enumerate(zip(groups,['A     等比批大小','B     显存边界附近'])):
    ax=fig.add_axes([.076+.486*i,.501,.399,.274])
    rs=[r for r in rows if r['group']==g]
    sizes=sorted(set(r['b'] for r in rs))
    ax.set_title(sub,loc='left',pad=9,fontsize=13,fontweight='bold')
    ax.set_xticks(range(len(sizes)),sizes)
    ax.set_xlabel('每批查询数 B',labelpad=4)
    ax.set_yticks(np.arange(0,25001,5000))
    ax.set_ylim(0,25300);ax.set_xlim(-.34,len(sizes)-.55)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    if not i:ax.set_ylabel('QPS')
    ax.grid(axis='y',color=light,alpha=.7,lw=.8)
    ax.spines[['top','left','right']].set_visible(False)
    ax.tick_params(length=0,pad=5)
    for j,(method,color,sym) in enumerate(zip(methods,colors,'os^')):
        xx=[];yy=[]
        for k,b in enumerate(sizes):
            vals=[r for r in rs if r['b']==b and r['method']==method and r['status']=='ok']
            if not vals:continue
            xx.append(k);yy.append(max(z['qps'] for z in vals))
        ax.plot(xx,yy,color=color,marker=sym,ms=6.3,mec='white',mew=.7,lw=2.3,zorder=3)
        if method=='prefetch':
            x=next(z for z in rs if z['b']==sizes[-1] and z['method']==method and z['w']==2)
            assert x['status']=='memory'
            ax.plot([xx[-1],len(sizes)-1],[yy[-1],x['qps']],'--',lw=1.2,color=color)
            ax.plot(len(sizes)-1,x['qps'],mfc='white',mec=color,mew=1.8,marker=sym,ms=7)
            ax.annotate(f"{x['vram_gib']:.2f} GiB",(len(sizes)-1,x['qps']),xytext=(-9,6),
                        textcoords='offset points',ha='right',color=gray,fontsize=10)
fig.text(.066,.392,'C     各策略最优点的墙钟占比',fontweight='bold',fontsize=13)
fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(stack,['核外开销与窗口控制','其他 GPU 核','距离核基础用时','HBM 写回竞争','直接等页'])],
           frameon=False,loc='center',bbox_to_anchor=(.565,.35),ncol=5,fontsize=10.4,columnspacing=1.9,handlelength=1.2)
ax=fig.add_axes([.262,.107,.607,.213])
vals=[best(g,m) for g in groups for m in methods]
loc=[6,5,4,2.6,1.6,.6]
for y,v in zip(loc,vals):
    left=0
    for j,(c,k) in enumerate(zip(stack,['residual_pct','other_gpu_pct','core_free_pct','contention_pct','idle_pct'])):
        amount=v[k]
        ax.barh(y,amount,height=.74,left=left,color=c)
        if amount>=8:
            ax.text(left+amount/2,y,f'{amount:.1f}%',color=ink if j==3 else 'white',ha='center',va='center',fontsize=9.6)
        left+=amount
    ax.text(102,y,f"{v['qps']:,.0f} QPS",va='center',fontsize=10.7)
    ax.text(-2,y,f"{labels[methods.index(v['method'])]}    {v['b']} × {v['w']}",ha='right',va='center',fontsize=10.4)
for y,t in [(5,'等比轮'),(1.6,'边界轮')]:ax.text(-32,y,t,ha='left',va='center',fontweight='bold')
ax.set(xlim=(0,100),ylim=(0,6.6));ax.axis('off')
fig.text(.066,.058,'实线按每个 B 选取达标的最佳在途批数 W。两轮使用不同的本机计时，分开比较。下图标签为 B × W。',color=gray,fontsize=10)
fig.text(.066,.031,'4060 Laptop 实测核与控制开销校准，H200 计算及 HBF 逐页回传为条件模拟。核外含主机整理、传输、同步和拟合残差。',color=gray,fontsize=10)
for ext in ['png','pdf']:fig.savefig(dst/f'h200.{ext}',dpi=160)
