"""Boundary sweep near the closed-loop 10 ms cutoff. Use the same-round controls."""
from pathlib import Path
import csv,sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.ticker import StrMethodFormatter
e=Path(__file__).resolve().parents[1]
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy='#1b4061';teal='#007d73';amber='#c06128';ink='#193247';gray='#54677a'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.5,'axes.unicode_minus':False,'axes.edgecolor':'#c5d0d8','text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray})
def load(name):
    with (e/f'results/edge-flow-001/raw/{name}.csv').open() as f:
        return [{k:(v if k in ('kind','method','status') else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
rows=load('policies')
stages=load('stages')
methods=['serial','prefetch','early']
labels=['整批串行','跨批预取','分组路由即发页']
colors=[navy,teal,amber]
def best(m):return max((z for z in rows if z['status']=='ok' and z['method']==m),key=lambda r:r['qps'])
winners=[best(m) for m in methods]
def point(m,b,w):return next(z for z in rows if z['method']==m and z['b']==b and z['w']==w)
def grid(a,axis='y'):
    a.spines[['top','right']].set_visible(False)
    a.grid(axis=axis,color='#e4eaf0',lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=5)
fig=plt.figure(figsize=(13.5,8.35),facecolor='white')
gs=fig.add_gridspec(2,2,left=.079,right=.972,bottom=.155,top=.811,hspace=.66,wspace=.32,width_ratios=[1.12,1.01])
a,b,c,d=[fig.add_subplot(g) for g in gs]
fig.text(.046,.941,'10 ms 延迟目标下的单副本检索',size=20)
fig.text(.047,.897,'LAION 30M    /    SPANN p35    /    固定 Recall@10 95.068%    /    独立接收 3 TB/s    /    7 GiB    /    GPU 分段实测与 HBF 重放',size=11.4,color=gray)
a.set_title('A    不同批大小下的吞吐与延迟',loc='left',pad=11,size=13)
grid(a)
series=[]
for m,l,col,w in zip(methods,labels,colors,[1,2,1]):
    data=sorted([r for r in rows if r['method']==m and r['w']==w and r['vram_gib']<=7],key=lambda z:z['b'])
    data=[r for r in data if r['mean_ms']<14.5]
    xx=np.array([r['mean_ms'] for r in data]);yy=np.array([r['qps'] for r in data])
    series.extend(yy)
    a.plot(xx,yy,'-',color=col,lw=1.8,label=f'{l} W{w}',alpha=.94)
    for x,y in zip(xx,yy):
        a.scatter(x,y,facecolor=col if x<=10 else 'white',edgecolor=col,s=23,zorder=4)
a.axvspan(10,15,color='#f4f5f7',zorder=0)
a.axvline(10,color='#825046',lw=1.2,ls='--')
a.set_xlabel('平均响应时间（ms），空心点超过目标')
a.set_ylabel('查询 / 秒')
a.set_xlim(3.5,14.5)
a.set_ylim(min(series)-100,max(series)+300)
a.legend(loc='lower right',fontsize=9,frameon=False,labelspacing=.25)
a.text(10.13,a.get_ylim()[1]-64,'10 ms',size=9,va='top',color='#825046')
a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
b.set_title('B    各策略最高达标 QPS 对应的带宽',loc='left',pad=11,size=13)
grid(b,'x')
y=np.arange(3)[::-1]
for i,(z,col) in enumerate(zip(winners,colors)):
    b.barh(y[i],z['wire_gbs'],color='#e1e8ec',height=.57)
    b.barh(y[i],z['useful_gbs'],color=col,height=.57)
    b.text(z['wire_gbs']+5,y[i],f"{z['wire_gbs']:.1f}",va='center',color=gray,size=10)
    b.text(z['useful_gbs']-5,y[i],f"{z['useful_gbs']:.1f}",va='center',ha='right',color='white',size=10.2)
b.set_yticks(y,[f"{l}\nB{int(z['b'])} · W{int(z['w'])}" for l,z in zip(labels,winners)],size=9.2)
b.set_xlim(0,1.18*max(z['wire_gbs'] for z in winners))
b.set_xlabel('GB/s，彩色为有效向量，灰色为其余回传')
c.set_title('C    两次路由的额外开销与提前取页收益',loc='left',pad=11,size=13)
grid(c)
sizes=sorted({int(z['b']) for z in rows})
saved=[];cost=[]
for size in sizes:
    i,j,k=[point(m,size,1) for m in ('serial','early','delay')]
    saved.append(1000*(k['exposed_ms']-j['exposed_ms']))
    cost.append(1000*(j['gpu_ms']-i['gpu_ms']))
idx=np.arange(len(sizes))
c.bar(idx-.18,cost,width=.36,color=amber,label='额外计算与控制')
c.bar(idx+.18,saved,width=.36,color=teal,label='节省等待')
c.set_ylabel('每批耗时（µs）');c.set_xticks(idx,sizes);c.set_xlabel('每批查询数 B（W1）')
c.set_ylim(0,1.28*max(cost+saved));c.legend(loc='upper left',ncol=2,fontsize=9,frameon=False)
d.set_title('D    各策略最高达标 QPS 的时间分解',loc='left',pad=11,size=13)
grid(d,'x')
st=[]
for z in winners:
    t=next(x for x in stages if x['b']==z['b'] and x['split']==(z['kind']=='early'))
    st.append([t['route_ms'],z['gpu_ms']-t['route_ms']-t['score_ms'],t['score_ms'],z['exposed_ms']])
left=np.zeros(3)
for v,l,col in zip(np.array(st).T,['路由','映射与控制','精排','暴露等待'],['#325c82','#a2b5c2',teal,amber]):
    d.barh(y,v,left=left,color=col,label=l,height=.56)
    left+=v
for i,z in enumerate(winners):
    d.text(left[i]+.12,y[i],f"{left[i]:.2f}",va='center',size=10)
d.set_xlim(0,1.19*left.max());d.set_yticks(y,labels,size=9.2)
d.set_xlabel('每批摊销时间（ms），含首尾排空')
d.legend(loc='upper center',bbox_to_anchor=(.5,-.26),fontsize=9,ncol=4,columnspacing=1.1,handlelength=1.2,frameon=False)
fig.text(.05,.040,'加密轮每档 1,024 条查询各两遍。平均延迟从准入计至 Top-10 完成，末批按实际查询数加权。C 中等待相对同页序延迟提交，额外计算相对整批路由。',size=9.5,color=gray)
for fmt in ['png','pdf']:
    fig.savefig(e/f'figures/frontier.{fmt}',dpi=155,bbox_inches='tight')
