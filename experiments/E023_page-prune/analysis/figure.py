"""Compare physical work, throughput and causal costs in the matched span replay."""
from pathlib import Path
import csv,sys
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
for w in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
e=Path(__file__).resolve().parents[1]
with (e/'analysis/paired.csv').open() as f:
    rows={(r['mode'],r['case']):r for r in csv.DictReader(f) if r['path']=='span' and r['ref_run']=='confirm-001'}
def v(m,k,case=None):return float(rows[m,case or m][k])
navy,green,orange,blue,red='#173B55','#007A70','#AE571D','#34739B','#B73D36'
ink,gray,line='#122E40','#506879','#D8E4E7'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.5,'axes.unicode_minus':False,
    'text.color':ink,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
fig=plt.figure(figsize=(13.3,8.3))
fig.text(.047,.92,'少读 2.31% 的页后，投影反馈的吞吐下降 21.15%',fontsize=21,fontweight='bold')
fig.text(.048,.862,'LAION 30M   /   单副本 SPANN p35   /   B64、W2   /   7 GiB   /   Recall@10  95.068%   /   10 ms 均值约束',fontsize=11.8,color=gray)
axes=[fig.add_axes(r) for r in [[.139,.553,.313,.201],[.632,.553,.321,.201],[.139,.165,.313,.216],[.632,.165,.321,.216]]]
for ax,title in zip(axes,['A    对比仅并行分段，少做多少工作','B    完整计费后的 QPS','C    有效带宽（GB/s）','D    分解投影反馈的时间变化（µs / 批）']):
    ax.set_title(title,loc='left',fontsize=12.6,fontweight='bold',pad=15)
    ax.grid(axis='x',lw=.7,color=line);ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
a,b,c,d=axes
names=['仅并行分段','三角界','三角界＋反馈','投影界','投影界＋反馈']
modes=['base','tri','tri_fb','pca','pca_fb'];colors=[navy,green,green,orange,orange]
for i,(label,k,co) in enumerate([('物理页','pages_q_pct',blue),('完整距离','scored_q_pct',green)]):
    for j,m in enumerate(modes[1:]):
        x=-v(m,k);y=3-j+(.162 if not i else -.162)
        a.barh(y,x,.262,label=label if j==0 else None,color=co)
        a.text(x+.046,y,f'{x:.2f}%',va='center',fontsize=9.3,color=co)
a.legend(loc='upper right',frameon=False,fontsize=9.7,ncol=2,columnspacing=1.1,handlelength=1.1)
a.set_xlim(0,3.5);a.set_ylim(-.55,3.6);a.set_xticks(range(4));a.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}%'))
a.set_yticks(range(3,-1,-1),names[1:])
for ax,field,fmt,limits,xt,step in [(b,'qps',',.0f',(26000,37300),[26000,29000,32000,35000],335),(c,'useful_gbs',',.1f',(860,1260),[900,1000,1100,1200],10)]:
    for j,(m,co) in enumerate(zip(modes,colors)):
        x=v(m,field)
        ax.scatter(x,4-j,s=72,c=co,zorder=4,marker='s' if m.endswith('fb') else 'o')
        ax.text(x+step,4-j,format(x,fmt),va='center',color=co,fontweight='bold',fontsize=10)
    if ax==c:ax.axvline(1000,ls='--',color=gray,lw=1)
    ax.set_yticks(range(4,-1,-1),names);ax.set_xlim(*limits);ax.set_ylim(-.55,4.55);ax.set_xticks(xt)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
def us(m,case=None):return v(m,'wall_us_delta',case)
g=us('base','barrier');fee_free=us('pca_fb','no_fee');net=us('pca_fb')
for j,x in enumerate([g,fee_free-g,net-fee_free,net]):
    color=navy if j==3 else (green if x<0 else red);y=3-j
    d.barh(y,x,.48,color=color)
    d.text(x+(9 if x>=0 else -9),y,f'{x:+.1f}',va='center',ha='left' if x>=0 else 'right',color=color,fontweight='bold')
d.axvline(0,lw=1,color=gray);d.axhline(.5,lw=1,color=line)
d.set_yticks([3,2,1,0],['推迟第二段发页','少读与少算','新增筛选及准备','总时间变化'])
d.set_xlim(-147,620);d.set_xticks([-100,0,150,300,450,600]);d.set_ylim(-.6,3.6)
fig.text(.049,.063,'连续范围回传   ·   有效带宽只计算实际保留的批内唯一向量   ·   D 依次改变发页时机、保留集合、判断费用，每步重放并计入重叠变化',color=gray,fontsize=10.1)
fig.text(.049,.028,'RTX 4060 Laptop 上测量 GPU 增量，H200 与 HBF 按模型重放。两遍使用同一组 1,024 条查询，延迟从批次准入开始计算。',color=gray,fontsize=10.1)
for ext in ['png','pdf']:fig.savefig(e/'figures'/('pruning.'+ext),dpi=165)
