"""Compare two separate throughput questions using the recorded, unrounded windows."""
from pathlib import Path
import csv, sys
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as p, font_manager as fm
from matplotlib.ticker import FuncFormatter
for w in ['Regular','Bold']:
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
p.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False})
E=Path(__file__).resolve().parents[1]
A=E/'analysis'/'pipeline-001'
def rows(f):
    with (A/f).open() as fp:return list(csv.DictReader(fp))
stages=rows('qps.csv')
m={}
for r in rows('maintenance.csv'):
    if r['source']=='E040' or (r['policy'].startswith('bypass-') and r['source'] in ('2b70/E041/controls-001','2b70/E041/slack-001')):
        assert r['policy'] not in m
        m[r['policy']]=r
assert round(float(m['bypass-idle8']['qps']))==34523
names=['batch8','slice8','bypass-slice8','bypass-idle8','bypass-slack8']
ink,grey,teal,navy,orange='#132F40','#4B6577','#057971','#32618D','#AA4B1F'
fig=p.figure(figsize=(13.2,7))
fig.text(.034,.91,'SPANN 的 38k QPS 从哪里来？',size=21,weight='bold',color=ink)
fig.text(.035,.852,'LAION 30M    /    Recall@10 95.137%    /    B64，7 GiB    /    SG3 模拟，2 µs 感测，每 bank 八路独立',color=grey,size=11.8)
def axes(left,labels):
    ax=fig.add_axes([left,.225,.316,.49])
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(0,46000);ax.set_xticks([0,10000,20000,30000,40000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{int(v/1000)}k' if v else '0'))
    ax.tick_params(axis='both',length=0,pad=7,colors=grey)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dce5eb')
    return ax
fig.text(.035,.766,'A    无刷新，逐步改变一项（QPS）',color=ink,size=13,weight='bold')
ax=axes(.16,['单批，取页后精排','单批，双槽流水','两批，双槽流水','换半精度路由','换 GEMM 路由','改用 100 页轮转'])
def bar(ax,y,v,c,h):
    ax.barh(y,v,color=c,height=h)
    ax.text(v+580,y,f'{v:,.0f}',color=ink,size=10,va='center')
for i,r in enumerate(stages):
    bar(ax,i,float(r['qps']),[navy,navy,navy,teal,teal,orange][i],.55)
fig.text(.523,.766,'B    原轮转版启用刷新，比较不同策略（QPS）',color=ink,size=13,weight='bold')
ax=axes(.663,['整组独占','每 8 页让读','绕过忙 die','旁路＋空闲优先','旁路＋精排空档'])
for i,n in enumerate(names):
    for j,(key,c) in enumerate([('qps',teal),('drained_qps',navy)]):
        bar(ax,i+(-.17 if j==0 else .17),float(m[n][key]),c,.29)
for x,c,t in [(.664,teal,'截至最后响应'),(.793,navy,'含后台排空')]:
    fig.add_artist(matplotlib.patches.Rectangle((x,.13),.014,.018,color=c,transform=fig.transFigure))
    fig.text(x+.02,.128,t,color=grey,size=10.3)
fig.text(.035,.057,'所有组保留 1.25 倍布局和批内合并。图 B 每遍 10 次迁移，排空包含最后一个旧块的回收。两列均为短窗口，不能直接外推稳态。',color=grey,size=10.3)
fig.savefig(E/'figures/pipeline.png',dpi=150,bbox_inches='tight',pad_inches=.25)
