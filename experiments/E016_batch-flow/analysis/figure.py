"""Latency frontier and critical-path accounting for the fixed cost trace."""
from pathlib import Path
import csv, sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.ticker import StrMethodFormatter
e=Path(__file__).resolve().parents[1]
dest=e/'figures'
src=e/'results/flow-001/raw'
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy='#17334a';teal='#008176';amber='#c96326';ink='#1c3140';gray='#516575'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.7,'axes.unicode_minus':False,'axes.edgecolor':'#c5d0d8','text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray})
def load(f):
    return [{k:(v if k in ('kind','method','status') else float(v)) for k,v in row.items()} for row in csv.DictReader((src/f).open())]
rows=load('policies.csv')
stages=load('stages.csv')
methods=['serial','prefetch','early']
labels=['整批串行','跨批预取','分组路由即发页']
colors=[navy,teal,amber]
def best(m):return max((z for z in rows if z['status']=='ok' and z['method']==m),key=lambda r:r['qps'])
winners=[best(m) for m in methods]
def pair(z):return f"B{int(z['b'])} · W{int(z['w'])}"
def point(m,b,w):return next(z for z in rows if z['method']==m and z['b']==b and z['w']==w)
def grid(a,axis='y'):
    a.spines[['top','right']].set_visible(False)
    a.grid(axis=axis,color='#e4eaf0',lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=5)
fig=plt.figure(figsize=(13.6,8.15),facecolor='white')
gs=fig.add_gridspec(2,2,left=.083,right=.973,bottom=.135,top=.817,hspace=.62,wspace=.32,width_ratios=[1,1.03])
a,b,c,d=[fig.add_subplot(g) for g in gs]
fig.text(.055,.945,'3 TB/s 接收下，批大小与发页时机如何影响单副本检索',size=19,weight='bold')
fig.text(.056,.899,'LAION 30M    /    SPANN p35    /    7 GiB    /    固定 Recall@10 95.068%    /    GPU 分段实测 + HBF 时序重放',size=11.5,color=gray)
a.set_title('A    10 ms 内各批大小的最高吞吐',loc='left',pad=11,size=13)
grid(a)
for m,l,col in zip(methods,labels,colors):
    bvals=sorted(set(int(z['b']) for z in rows if z['method']==m))
    y=[max((z['qps'] for z in rows if z['b']==k and z['method']==m and z['status']=='ok'),default=np.nan) for k in bvals]
    a.plot(np.log2(bvals),y,'o-',color=col,label=l,ms=5,lw=2)
a.set_xticks(np.arange(7),[1,2,4,8,16,32,64])
a.set_xlabel('每批查询数 B（未达标处留空）')
a.set_ylabel('查询 / 秒')
a.set_ylim(0,1.18*max(z['qps'] for z in winners))
a.legend(loc='upper left',frameon=False,fontsize=9,labelspacing=.35)
a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
b.set_title('B    增加入场批次对平均延迟的影响',loc='left',pad=11,size=13)
grid(b)
for size,col in zip([8,16,32],[navy,teal,amber]):
    r=[z for z in rows if z['kind']=='bulk' and z['b']==size and z['w']<=6 and z['vram_gib']<=7]
    b.plot([z['w'] for z in r],[z['mean_ms'] for z in r],'o-',lw=2,ms=5,label=f'B{size}',color=col)
b.axhline(10,color='#943f45',ls='--',lw=1.2)
b.set_ylabel('准入至完成（ms）')
b.set_xlabel('在途批次上限 W（W1 为串行）')
b.set_xticks([1,2,3,4,6]);b.set_ylim(bottom=0)
b.legend(frameon=False,ncol=3,fontsize=9,loc='upper left',columnspacing=.85)
b.text(5.95,10.42,'10 ms',ha='right',color='#943f45',size=9)
c.set_title('C    各策略最佳达标点的端到端带宽',loc='left',pad=11,size=13)
grid(c,'x')
y=np.arange(3)[::-1]
for i,(z,col) in enumerate(zip(winners,colors)):
    c.barh(y[i],z['wire_gbs'],color='#e1e8ec',height=.61)
    c.barh(y[i],z['useful_gbs'],color=col,height=.61)
    c.text(z['wire_gbs']+5,y[i],f"{z['wire_gbs']:.1f}",va='center',color=gray,size=10)
    c.text(z['useful_gbs']-5,y[i],f"{z['useful_gbs']:.1f}",va='center',ha='right',color='white',size=10.2)
c.set_yticks(y,[l+'\n'+pair(z) for l,z in zip(labels,winners)],size=9.2)
c.set_xlim(0,1.18*max(z['wire_gbs'] for z in winners))
c.set_xlabel('GB/s，彩色为有效向量，灰色为其余回传')
d.set_title('D    最佳达标点的每批关键路径',loc='left',pad=11,size=13)
grid(d,'x')
st=[]
for z in winners:
    t=next(x for x in stages if x['b']==z['b'] and x['split']==(z['kind']=='early'))
    st.append([t['route_ms'],z['gpu_ms']-t['route_ms']-t['score_ms'],t['score_ms'],z['exposed_ms']])
left=np.zeros(3)
for v,l,col in zip(np.array(st).T,['路由','映射与控制','精排','暴露等待'],['#325c82','#a2b5c2',teal,amber]):
    d.barh(y,v,left=left,color=col,label=l,height=.58)
    left+=v
for i,z in enumerate(winners):
    d.text(left[i]+.09,y[i],f"{left[i]:.2f}",va='center',size=10)
d.set_xlim(0,1.17*left.max());d.set_yticks(y,labels,size=9.2)
d.set_xlabel('每批摊销时间（ms），含首尾排空')
d.legend(loc='upper center',bbox_to_anchor=(.5,-.27),fontsize=9,ncol=4,columnspacing=1.1,handlelength=1.2,frameon=False)
fig.text(.06,.027,'固定 1,024 条查询各两遍。有效带宽按批内唯一向量字节计，延迟从闭环准入起计。分组发页将每批拆为两次独立路由。',size=9.7,color=gray)
fig.savefig(dest/'flow.png',dpi=160,bbox_inches='tight')
fig.savefig(dest/'flow.pdf',bbox_inches='tight')
