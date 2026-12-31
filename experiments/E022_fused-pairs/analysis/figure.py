"""All contrasts in one calibration. Full-resolution and vector exports."""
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
def read(file):return list(csv.DictReader((e/'analysis'/file).open()))
rows=read('sweep.csv');gpu=read('gpu.csv')
def row(case,path='span'):
    run='parallel-001' if case.startswith('parallel') else 'confirm-001'
    r,=[r for r in rows if r['case']==case and r['path']==path and r['run']==run and r['ref_run']=='confirm-001']
    return r
def device(mode,k):
    r,=[r for r in gpu if r['run']=='confirm-001' and r['mode']==mode and r['path']=='span']
    return float(r[k])
navy,teal,rust,slate,amber='#214767','#00796D','#AD493C','#567AA5','#BF852E'
ink,gray,line='#132F43','#50697B','#DBE5E9'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.5,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
fig=plt.figure(figsize=(14,9.4))
fig.text(.056,.93,'减少 11.62% 的重复评分，端到端能省多少？',fontsize=21,fontweight='bold')
fig.text(.056,.885,'LAION 30M   /   单副本 SPANN p35   /   B64、W2   /   7 GiB   /   Recall@10  95.068%   /   同一批 1,024 条查询重放两遍',fontsize=11.7,color=gray)
axes=[fig.add_axes(r) for r in [[.116,.565,.333,.215],[.587,.565,.36,.215],[.116,.162,.333,.235],[.587,.162,.36,.235]]]
for ax,title in zip(axes,['A    每批 GPU 距离核耗时变化','B    连续范围的端到端 QPS','C    相对原方案每批多用的时间（µs）','D    相同召回下的有效带宽（GB/s）']):
    ax.set_title(title,fontweight='bold',loc='left',fontsize=13.4,pad=22)
    ax.spines[['left','right','top']].set_visible(False);ax.tick_params(length=0,pad=5);ax.set_axisbelow(True)
    ax.grid(axis='x',color=line,lw=.8)
a,b,c,d=axes
for i,(mode,color,name) in enumerate([('fused',rust,'逐行归属'),('head',teal,'列表归属')]):
    for j,v in enumerate([device(mode,'hot_pct'),device(mode,'cold_pct')]):
        y=1-j+(.16 if i==0 else -.16)
        a.barh(y,v,.25,color=color,label=name if j==0 else None)
        a.text(v-.15,y,f'{v:+.2f}%',va='center',ha='right',color=color,fontweight='bold')
a.set_yticks([1,0],['缓存代理','真实向量']);a.set_xlim(-15,.6);a.set_ylim(-.5,1.75)
a.axvline(0,color=gray,lw=.9);a.legend(loc='upper left',frameon=False,ncol=2,fontsize=10)
a.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}%'))
names=['原方案','逐行归属','列表归属','仅并行分段']
cases=['control','fused','head','parallel_cold'];colors=[navy,rust,teal,slate]
for i,(case,color) in enumerate(zip(cases,colors)):
    x=float(row(case)['qps'])
    b.scatter(x,3-i,color=color,s=80,zorder=5);b.text(x+98,3-i,f'{x:,.0f}',va='center',fontweight='bold',color=color)
b.axvline(float(row('control')['qps']),linestyle='--',color=gray,lw=1)
b.set_yticks(range(3,-1,-1),names);b.set_xlim(32600,36900);b.set_ylim(-.5,3.5)
b.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
keys=['front_delta_us','prep_delta_us','score_delta_us','contention_delta_us','wait_delta_us','delta_us']
for i,(case,color,name) in enumerate([('fused',rust,'逐行归属'),('head',teal,'列表归属')]):
    for j,k in enumerate(keys):
        v=float(row(case)[k])
        if k=='score_delta_us':v+=float(row(case)['post_delta_us'])
        y=5-j+(.16 if not i else -.16)
        c.barh(y,v,.26,color=color,label=name if j==0 else None)
        c.text(v+(4 if v>=0 else -4),y,f'{v:+.1f}',fontsize=9.3,va='center',ha='left' if v>=0 else 'right',color=color)
c.set_yticks(range(5,-1,-1),['发页','分段准备','评分与合并','HBM 争用','等页','净变化'])
c.axvline(0,color=gray,lw=.9);c.axhline(.5,color=gray,lw=.7)
c.set_xlim(-99,215);c.set_ylim(-.55,5.55)
for j,(path,off,style,lab) in enumerate([('full',.15,'o','整页'),('span',-.15,'s','连续范围')]):
    for i,case in enumerate(cases):
        v=float(row(case,path)['useful_gbs']);y=3-i+off
        d.scatter(v,y,color=colors[i],marker=style,s=49,zorder=4)
        d.text(v+5,y,f'{v:,.1f}',va='center',color=colors[i],fontweight='bold',fontsize=9.7)
    d.scatter([],[],marker=style,s=38,color=gray,label=lab)
d.set_yticks(range(3,-1,-1),names);d.set_xlim(970,1280);d.set_ylim(-.6,4.1)
d.axvline(1000,color=rust,lw=1,linestyle='--')
d.legend(loc='upper left',frameon=False,ncol=2)
d.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
fig.text(.056,.061,'A 为 RTX 4060 Laptop 实测。B–D 为第二轮 H200 + HBF 模拟，含发布、归属、合并与争用。C 使用连续范围，负数表示节省。',fontsize=10.8,color=gray)
fig.text(.056,.030,'仅并行分段使用冷缓存对照，保留所有重复评分。有效带宽只计批内去重向量，每查询 34.004 MB。延迟从准入开始，不含外部排队。',fontsize=10.8,color=gray)
for ext in ('pdf','png'):fig.savefig(e/'figures'/('pairs.'+ext),dpi=155)
