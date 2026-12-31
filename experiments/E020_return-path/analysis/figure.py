"""Render the E020 comparisons, using repository-local plotting dependencies."""
from pathlib import Path
import csv,sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
for weight in ('Regular','Bold'):
    fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc')
E=Path(__file__).resolve().parents[1]
def read(name):
    with (E/'analysis'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
s={r['label']:r for r in read('selection')}
rows=read('sweep')
navy,teal,orange,red='#26486D','#007C70','#C3751D','#A04645'
ink,gray,line='#142F44','#50697B','#D9E4EA'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
fig=plt.figure(figsize=(13.4,9.25))
fig.text(.065,.93,'绕过 HBM 省下向量读写，共享 GPU 仍低于 1 TB/s',fontsize=20,fontweight='bold')
fig.text(.065,.886,'LAION 30M   /   SPANN 单副本 p35   /   B64 · W2   /   7 GiB   /   Recall@10  95.068%   /   H200 + HBF 条件模拟',fontsize=12,color=gray)
ax=[fig.add_axes(z) for z in [[.085,.551,.386,.231],[.574,.551,.386,.231],[.085,.16,.386,.232],[.574,.16,.386,.232]]]
for a,title in zip(ax,['A    有效向量带宽（GB/s）','B    每查询向量 HBM 访问量（MB）','C    64 MiB 队列下的评分资源分配','D    队列容量与有效带宽']):
    a.set_title(title,loc='left',fontsize=13,pad=16,fontweight='bold')
    a.spines[['top','right','left']].set_visible(False);a.tick_params(length=0,pad=5);a.set_axisbelow(True)
    a.grid(axis='y',color=line,lw=.8)
    if a!=ax[1]:
        a.axhline(1000,color=red,lw=1.3,ls=(0,(4,3)),zorder=1)
        a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
def vals(keys,col):
    return np.array([float(s[k][col]) for k in keys])
a,b,c,d=ax
ys=vals(['full','mask','fine','engine'],'useful_gbs')
x=np.arange(4)
a.bar(x,ys,.63,color=[navy,navy,teal,orange])
for i,y in enumerate(ys):a.text(i,y+6,f'{y:,.0f}',ha='center',va='bottom',fontsize=11.4,fontweight='bold')
a.set_xticks(x,['整页落位','选择性落位','共享 GPU\n直通','额外评分器\n直通'])
a.set_ylim(0,1400);a.set_yticks([0,500,1000,1250])
a.text(1.6,1023,'1 TB/s 目标',ha='center',color=red,fontsize=9.4)
bkeys=['full','mask','landed_busy','direct']
w,r=vals(bkeys,'hbm_write_MB_q'),vals(bkeys,'hbm_read_MB_q')
b.bar(x,w,.63,color=navy,label='写入')
b.bar(x,r,.63,bottom=w,color='#779FBF',label='读出')
for i,(v,u) in enumerate(zip(w,r)):
    if v:
        b.text(i,v/2,f'{v:.1f}',color='white',ha='center',va='center')
        b.text(i,v+u/2,f'{u:.1f}',color='white',ha='center',va='center')
    b.text(i,v+u+2,f'{v+u:.1f}',ha='center',va='bottom',fontweight='bold')
b.set_xticks(x,['整页落位','选择性落位','同评分器\n先落位','同评分器\n直通'])
b.set_yticks([0,25,50,75,100]);b.set_ylim(0,123);b.legend(ncol=2,loc='upper right',frameon=False,handlelength=1.2)
def curve(a,pts,col,color,marker,label):
    pts=sorted(pts,key=lambda r:float(r[col]))
    def data(p):
        return (float(p[col])*(100 if col=='sm_fraction' else 1),float(p['useful_gbs']))
    x,y=zip(*map(data,pts))
    a.plot(x,y,color=color,lw=2.3,label=label)
    for row in pts:
        a.plot(*data(row),marker,ms=5.5,mew=1.35,mec=color,mfc=color if row['status']=='ok' else 'white')
curve(c,[r for r in rows if r['path']=='direct' and r['policy'] in ('main','fine') and r['fifo_mib']=='64.0'],'sm_fraction',teal,'o','共享 GPU')
c.set_ylim(300,1060);c.set_yticks([400,600,800,1000]);c.set_ylabel('有效 GB/s')
c.set_xticks([25,37.5,50,62.5,75,87.5]);c.set_xlabel('分给评分的 SM 比例（%）')
c.annotate(f"{100*float(s['fine']['sm_fraction']):.1f}%  ·  {ys[2]:.0f} GB/s",xy=(51.52,ys[2]),xytext=(53,943),color=teal,fontsize=10.4,fontweight='bold')
c.text(56,421,'空心点超过 10 ms',fontsize=10,color=gray)
for path,rho,color,m,label in [('engine',0,orange,'s','额外评分器'),('direct',.5,teal,'o','共享 GPU 50%')]:
    pts=[r for r in rows if r['path']==path and r['policy'] in ('main','extra_hw','fifo') and float(r['sm_fraction'])==rho]
    curve(d,pts,'fifo_mib',color,m,label)
d.set_ylim(100,1340);d.set_yticks([250,500,750,1000,1250]);d.set_ylabel('有效 GB/s')
d.set_xlabel('预留片上队列（MiB）');d.set_xticks([4,16,24,32,40,48,64]);d.legend(loc='lower right',frameon=False,fontsize=10.3)
fig.text(.066,.051,'有效带宽按每批不同向量计。HBM 只列数据库向量的逻辑读写。额外评分器与前端并行，算力等同于整卡评分代理。',color=gray,fontsize=10.8)
for ext in ('png','pdf'):
    fig.savefig(E/'figures'/('paths.'+ext),dpi=170,bbox_inches='tight',pad_inches=.23)
