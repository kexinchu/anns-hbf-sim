"""Bandwidth accounting, labels from the reproduced counters and target identities."""
from pathlib import Path
import sys,csv
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
for w in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
e=Path(__file__).resolve().parents[1]
def load(p):
    with p.open() as f:return {r['case']:{k:float(v) for k,v in r.items() if k!='case' and v} for r in csv.DictReader(f)}
data=load(e/'results/replay-001/raw/grid.csv')
t=load(e/'analysis/limits.csv')['head_span']
cur=data['head_span']
ink,gray,teal,orange,navy,light='#122E43','#485F72','#00796D','#AD501D','#35648C','#D9E5EB'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                     'text.color':ink,'axes.edgecolor':light,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
fig=plt.figure(figsize=(14.3,8.55))
fig.text(.048,.922,'有效带宽要从 1.196 升到 2 TB/s，取页和 GPU 处理都必须更快',fontsize=20,weight='bold')
fig.text(.049,.87,'LAION 30M    /    单副本 SPANN p35    /    B64、W2    /    7 GiB    /    Recall@10 95.068%    /    H200 + HBF 条件模拟',fontsize=11.6,color=gray)
def panel(x,y,w,h,title,lim,ticks):
    a=fig.add_axes([x,y,w,h])
    fig.text(x-.103,y+h+.035,title,fontsize=13,weight='bold')
    a.set_axisbelow(True);a.grid(axis='x',lw=.8,color=light)
    for side in ('left','right','top'):a.spines[side].set_visible(False)
    a.set_xlim(0,lim);a.set_xticks(ticks);a.tick_params(length=0,pad=6,labelsize=10.3)
    a.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    return a
def bars(ax,labs,v,colors,fmt,dy=.54):
    y=np.arange(len(v))[::-1]
    ax.set_yticks(y,labs);ax.set_ylim(-.53,len(v)-.47)
    ax.barh(y,v,color=colors,height=dy)
    for i,n in zip(y,v):
        ax.text(n+ax.get_xlim()[1]*.016,i,format(n,fmt),va='center',weight='bold',fontsize=10.4)
a=panel(.15,.554,.309,.225,'A   每个请求占用 QD 的时间（µs）',25,[0,5,10,15,20])
bars(a,['感测','同一读单元排队','通道和接收合计'],[cur['sense_us'],cur['bank_us'],cur['residence_us']-cur['sense_us']-cur['bank_us']],[navy,orange,gray],'.2f')
fig.text(.048,.469,'平均占用 32.55 µs。QD 全满时，要达到目标须降到 22.36 µs。',fontsize=10.3,color=gray)
a=panel(.635,.554,.318,.225,'B   每 64 条查询的处理周期（µs）',1050,[0,250,500,750,1000])
bars(a,['精排基础时间','路由、发页与准备','通知、合并与回收','HBM 争用','显式等页'],[cur[k+'_us'] for k in ('score','front','other','contention','wait')],[navy,navy,navy,orange,orange],',.0f',.59)
fig.text(.532,.469,'当前 1,820 µs。即使没有争用和等页，仍需 1,579 µs，目标为 1,088 µs。',fontsize=10.3,color=gray)
def compare(x,w,title,labels,keys,colors):
    a=panel(x,.168,w,.201,title,2750,[0,500,1000,1500,2000,2500])
    bars(a,labels,[data[k]['useful_gbs'] for k in keys],colors,',.0f')
    a.axvline(2000,ls=(0,(3,3)),color=orange,lw=1.5,zorder=1)
compare(.15,.309,'C   端到端有效带宽（GB/s）',['当前方案','去掉同单元排队','计算与控制减半','两项同时改变'],['head_span','nobank_span','faster_span','faster_nobank_span'],[teal,navy,navy,navy])
compare(.635,.318,'D   地址全部就绪时的存储有效带宽（GB/s）',['整页','连续范围','范围且无同单元排队'],['supply_full','supply_span','supply_nobank_span'],[navy,navy,orange])
fig.text(.048,.082,'虚线为 2 TB/s。C 将路由、计算和控制时间减半时仍保留 HBM 带宽下界。D 取消 GPU 和页槽限制，保留原始页序及 QD 20,000。',fontsize=10.6,color=gray)
fig.text(.048,.039,'取消同一读单元的排队属于理想对照。各柱均以批内去重后的有效向量字节计算，D 不代表端到端检索性能。',fontsize=10.6,color=gray)
for ext in ('png','pdf'):fig.savefig(e/'figures'/('limits.'+ext),dpi=165)
