"""Make closed throughput and open-load latency explicit, labels from the CSV."""
import csv,sys
from pathlib import Path
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as p,font_manager as fm
from matplotlib.ticker import StrMethodFormatter,NullLocator
for weight in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc')
E=Path(__file__).resolve().parents[1];a=E/'analysis'
def read(name):
    with (a/name).open() as f:return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
r=read('closed.csv');op=read('open.csv')
ink,slate,teal,orange,blue,grid='#102C40','#485F72','#00776B','#B04B16','#315F89','#DCE6ED'
p.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,'text.color':ink,'axes.edgecolor':grid,'ytick.color':slate,'xtick.color':slate,'pdf.fonttype':3})
fig=p.figure(figsize=(14.8,8.3))
fig.text(.05,.925,'SPANN 读刷新压力测试',fontsize=22,weight='bold')
fig.text(.05,.872,'LAION 30M    /    B64、W2    /    每块一百万次读触发    /    H200 + HBF 条件模拟    /    固定 Recall@10 95.068%',color=slate,fontsize=12)
def axes(x,y,w,h):
    ax=fig.add_axes([x,y,w,h])
    ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.8)
    for s in ['top','left','right']:ax.spines[s].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10)
    return ax
x=np.array([j['us']/1000 for j in r[1:]])
for j in (0,1):
    left=.084+j*.484;ax=axes(left,.48,.386,.268)
    fig.text(left-.034,.79,['A    饱和吞吐量（QPS）','B    准入后延迟（ms）'][j],weight='bold',fontsize=13)
    ax.set_xscale('log');ax.set_xticks([.1,.25,.5,1,2,4,10,52.6],['0.1','0.25','0.5','1','2','4','10','52.6'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(.084,78);ax.set_xlabel('单次同 die 连续排他时间（ms，对数轴）',labelpad=7,size=10.5,color=slate)
    vec=lambda k:np.array([row[k] for row in r[1:]])
    if j==0:
        ax.set_ylim(0,40100);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.fill_between(x,vec('qps_low'),vec('qps_high'),color='#BFE3DE',alpha=.85)
        ax.plot(x,vec('qps'),'-o',color=teal,ms=4,lw=2)
        ax.axhline(r[0]['qps'],ls='--',lw=1,color=slate)
        ax.text(2.1,36100,f"无刷新 {r[0]['qps']:,.0f}",size=10,color=slate)
        idx=np.where(x==1)[0][0]
        ax.annotate(f"{vec('qps')[idx]:,.0f}",(1,vec('qps')[idx]),xytext=(8,2),textcoords='offset points',fontsize=11,weight='bold',color=teal)
        ax.text(.11,3200,'阴影为八组初始计数的范围',color=slate,fontsize=9.7)
    else:
        ax.set_yscale('log');ax.set_ylim(2.6,160);ax.set_yticks([3,5,10,20,50,100],['3','5','10','20','50','100'])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.plot(x,vec('mean_ms'),'-o',lw=2,color=blue,ms=4,label='均值')
        ax.plot(x,vec('p99_ms'),'-o',lw=2,color=orange,ms=4,label='P99')
        ax.axhline(10,color=slate,ls='--',lw=1);ax.text(.105,11.4,'10 ms',color=slate,size=10)
        ax.legend(frameon=False,loc='upper left',ncol=2,fontsize=10)
fig.text(.05,.336,'C    同样 1 ms 排他，输入速率越接近或超过服务能力，排队影响越大',weight='bold',size=13)
ax=axes(.085,.116,.6,.156)
def lookup(us,key):return np.array([row[key] for row in op if row['us']==us])
a1=lookup(1000,'service_ms');a2=lookup(1000,'queue_ms');a3=lookup(0,'mean_ms')
xt=np.arange(4)
ax.bar(xt-.17,a3,width=.3,color='#B7C8D4');ax.bar(xt+.17,a1,width=.3,color=blue);ax.bar(xt+.17,a2,bottom=a1,width=.3,color=orange)
ax.set_xticks(xt,[f'{v:,.0f} QPS' for v in lookup(0,'rate')]);ax.set_ylim(0,max(a1+a2)*1.25)
ax.set_ylabel('平均响应（ms）',size=10.5);ax.set_yticks([0,5,10,15] if max(a1+a2)>13 else [0,4,8,12])
for i,v in enumerate(a1+a2):
    ax.text(i+.17,v+.35,f'{v:.2f}',ha='center',size=10.1,weight='bold')
for i,(name,color) in enumerate([('无刷新', '#B7C8D4'),('1 ms 刷新，准入后服务',blue),('1 ms 刷新，外部排队',orange)]):
    y=.25-.056*i
    fig.add_artist(mpl.patches.Rectangle((.733,y),.014,.02,fc=color,transform=fig.transFigure));fig.text(.756,y+.002,name,fontsize=10.5)
fig.text(.05,.038,'定速输入为完整 B64，每轮 64 批，图 C 统计到达至完成。过载点只反映有限窗口。排他时长为假设值，未计入寿命与磨损。',size=10,color=slate)
for ext in ['png','pdf']:fig.savefig(E/'figures'/('refresh.'+ext),dpi=150,bbox_inches='tight',pad_inches=.25)
