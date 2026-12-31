"""E024 matched continuous-range results and physical selectivity."""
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
def table(f):return {r['mode']:r for r in csv.DictReader((e/'analysis'/f).open())}
s=table('sweep.csv');sl=table('selectivity.csv')
navy,green,orange,blue,red='#173B55','#00786D','#A75217','#466D9B','#B73D36'
ink,gray,line='#122E40','#506879','#D8E4E7'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.5,'axes.unicode_minus':False,
    'text.color':ink,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
fig=plt.figure(figsize=(13.8,8.6))
x=np.arange(7)
def ar(k,l='new',db=s):return np.array([float(db[l+'_'+str(1<<i)][k]) for i in range(7)])
def base(k,l='old'):return float(s[l+'_0'][k])
def curve(ax,data,color,name,mark='o',**opts):
    ax.plot(x,data,color=color,label=name,marker=mark,ms=5.8,lw=2,**opts)
fig.text(.053,.925,'按距离重排后，块级联合下界最多跳过 0.21% 的页',fontsize=21,fontweight='bold')
fig.text(.054,.87,'LAION 30M    /    单副本 SPANN p35    /    B64、W2    /    7 GiB    /    Recall@10 95.068%    /    每遍平均延迟 ≤ 10 ms',fontsize=11.6,color=gray)
axes=[fig.add_axes(r) for r in [[.088,.57,.385,.19],[.577,.57,.382,.19],[.088,.198,.385,.20],[.577,.198,.382,.20]]]
for ax,title in zip(axes,['A    每查询少发出的页数','B    新布局每查询的块判断次数','C    吞吐量（QPS）','D    实际有效带宽（GB/s）']):
    ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=13)
    ax.grid(axis='y',lw=.8,color=line);ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=5)
    ax.set_xticks(x,[str(1<<i) for i in x]);ax.set_xlabel('物理页 / 块',color=gray,labelpad=4)
    ax.set_xlim(-.25,6.65)
    for sp in ax.spines.values():sp.set_visible(False)
a,b,c,d=axes
curve(a,ar('save_q'),green,'新布局')
curve(a,ar('save_q','old'),blue,'旧布局','s',linestyle='--')
a.set_ylim(18,34);a.set_yticks([20,24,28,32])
a.legend(loc='upper right',ncol=2,fontsize=9.8,frameon=False)
b.bar(x,ar('groups_q'),width=.58,color=blue)
b.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
b.set_ylim(0,23500);b.set_yticks([0,5000,10000,15000,20000])
for i,v in enumerate(ar('groups_q')):b.text(i,v+500,f'{v:,.0f}',color=navy,ha='center',fontsize=9.5)
for ax,key,free,fmt in [(c,'qps','no_fee_qps',',.0f'),(d,'useful_gbs','no_fee_gbs',',.1f')]:
    anchor=base(key)
    ax.axhline(anchor,color=navy,linestyle='--',lw=1.4,label='仅并行分段')
    curve(ax,ar(free),blue,'免判断费','^')
    curve(ax,ar(key),orange,'完整计费')
    vals=np.r_[ar(free),ar(key),anchor]
    delta=np.ptp(vals)
    ax.set_ylim(min(vals)-delta*.22,max(vals)+delta*.4)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    for arr,col in [(ar(key),orange),(ar(free),blue)]:
        ax.text(6.12,arr[-1],format(arr[-1],fmt),fontsize=9.4,color=col,ha='left',va='center',fontweight='bold')
    ax.legend(loc='upper center',ncol=3,fontsize=9.4,columnspacing=1.,frameon=False,handlelength=1.8)
fig.text(.055,.07,'C、D 中，两条实线均为新布局。免判断费保留实际的页序、评分和合并成本。有效带宽只计批内唯一有效向量。',color=gray,fontsize=10.6)
fig.text(.055,.036,'RTX 4060 Laptop 实测增量，H200 + HBF 条件模拟。连续范围回传，滚动 QD 20,000。同组 1,024 条查询重放两遍。',color=gray,fontsize=10.6)
for ext in ('png','pdf'):fig.savefig(e/'figures'/('blocks.'+ext),dpi=160)
