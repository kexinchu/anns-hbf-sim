"""Scientific plots for the full sweep. Run from repository root."""
from pathlib import Path
import sys,csv,json
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from report import e,a,cfg,single,pick,summary
for w in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
ink,gray,teal,orange,navy,light='#122E43','#495E70','#00796D','#A34713','#30608A','#DFE9EE'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                     'text.color':ink,'axes.edgecolor':light,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
test=len(sys.argv)>1
base,rows=summary(sys.argv[1] if test else 'grid-001')
top=pick(rows);bw=pick(rows,'useful_gbs');hit=pick(rows,'hit_pct')
P=cfg['P'];G=cfg['grains']
data=[[single(rows,P=p,grain=g) for g in G] for p in P]
fig=plt.figure(figsize=(15.6,9.20))
fig.text(.043,.925,'双页缓存与 64 B 分阶段回传的取舍',weight='bold',size=21)
fig.text(.044,.877,'LAION 30M   /   SPANN p35 单副本   /   7 GiB   /   B64、W2   /   Recall@10 95.068%   /   H200 + HBF 条件模拟',color=gray,size=11.8)
fig.text(.044,.825,'一次连续范围回传基线     {:,.0f} QPS     ｜     有效带宽 {:,.1f} GB/s     ｜     平均响应 {:.3f} ms'.format(base['qps'],base['useful_gbs'],base['mean_ms']),weight='bold',size=12,color=navy)
def grid(i,k,title,color,fmt):
    x=.066+i*.319;w=.27
    ax=fig.add_axes([x,.344,w,.342])
    arr=np.array([[r[k] for r in row] for row in data])
    cm=LinearSegmentedColormap.from_list('metric',['#F1F6F7',color])
    ax.imshow(arr,aspect='auto',cmap=cm)
    ax.set_xticks(range(len(G)),['1,024','4,096','16,384','65,536','524,288'],size=9.6)
    ax.set_yticks(range(len(P)),[str(p) for p in P],size=10.2)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel('每组首读页数',size=10.4,labelpad=8,color=gray)
    if i==0:ax.set_ylabel('每向量首次回传字节数',size=10.6,labelpad=10,color=gray)
    fig.text(x-.005,.733,title,weight='bold',size=12.8)
    best=pick(rows,k)
    for y,row in enumerate(data):
        for j,r in enumerate(row):
            v=r[k]
            ratio=(v-arr.min())/(arr.max()-arr.min())
            label=fmt(v)
            if not r['passed']:label+='*'
            ax.text(j,y,label,ha='center',va='center',color='white' if ratio>.52 else ink,
                    weight='bold' if r==best else 'normal',size=9.6)
            if r==best:ax.add_patch(Rectangle((j-.47,y-.464),.94,.928,fill=False,edgecolor='#FFC868',lw=2.5))
    for b in np.arange(.5,6.5):ax.axhline(b,color='white',lw=1)
    for b in np.arange(.5,4.5):ax.axvline(b,color='white',lw=1)
    for s in ax.spines.values():s.set_visible(False)
grid(0,'qps','A   吞吐量（QPS）',navy,lambda x:f'{x:,.0f}')
grid(1,'useful_gbs','B   实际有效带宽（GB/s）',teal,lambda x:f'{x:.1f}')
grid(2,'hit_pct','C   补读命中率（%）','#804626',lambda x:f'{x:.2f}' if x>=.005 or not x else '<0.01')
fig.text(.045,.223,'黄色框标出各指标在平均延迟达标配置中的最大值。* 表示至少一遍平均响应超过 10 ms。命中率的分母仅含需要补读的页。',size=10.7,color=gray)
fig.add_artist(plt.Line2D([.045,.954],[.19,.19],transform=fig.transFigure,color=light,lw=1.4))
def stat(x,title,r,metric,desc):
    fig.text(x,.143,title+'    '+metric,weight='bold',size=12.8)
    fig.text(x,.097,f"{r['P']:.0f} B  /  {r['grain']:,.0f} 页   ·   "+desc,size=10.4,color=gray)
stat(.045,'最快',top,f"{top['qps']:,.0f} QPS",f"对基线 {top['qps_change_pct']:+.1f}%")
stat(.363,'最高有效带宽',bw,f"{bw['useful_gbs']:.1f} GB/s",f"对基线 {bw['bw_change_pct']:+.1f}%")
stat(.682,'最高补读命中率',hit,f"{hit['hit_pct']:.2f}%",f"每查免 {hit['avoided_q']:.1f} 次感测")
fig.text(.045,.042,'实际有效字节按批内去重，计入所需的前缀与后缀。判断与评分使用 RTX 4060 Laptop 标定，分组调度另计。',size=10.2,color=gray)
dest=Path('/tmp/e028-preview') if test else e/'figures/feedback'
fig.savefig(str(dest)+'.png',dpi=140,bbox_inches='tight',pad_inches=.25)
if not test:fig.savefig(str(dest)+'.pdf',bbox_inches='tight',pad_inches=.25)
