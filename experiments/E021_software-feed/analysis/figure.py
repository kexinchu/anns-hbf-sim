"""Paper figure, all values sourced from the first calibration and its W sweep."""
from pathlib import Path
import csv,sys
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import StrMethodFormatter
from matplotlib.lines import Line2D
for weight in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc')
E=Path(__file__).resolve().parents[1]
with (E/'analysis/sweep.csv').open() as f:rows=list(csv.DictReader(f))
def get(kind,path,w=2,run='window',fee=0):
    key=f'{kind}_{path}_2048_2_{w}_{fee}_0'
    r,=[v for v in rows if v['run']==run and v['key']==key]
    return {k:float(v) for k,v in r.items() if k not in ('key','path','run','route','status')}
navy,teal,amber,red='#26486D','#007B70','#D79234','#AF4F42'
ink,gray,line='#132F43','#50697B','#DBE5E9'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.7,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':line,'ytick.color':gray,'xtick.color':gray,
    'pdf.fonttype':42,'figure.facecolor':'#FFFFFF'})
fig=plt.figure(figsize=(13.8,9.55))
fig.text(.061,.927,'把检索前端留在 GPU 上，整页落 HBM 也能跨过 1 TB/s',fontsize=19.5,fontweight='bold')
fig.text(.061,.88,'LAION 30M   /   SPANN p35 单副本   /   Recall@10  95.068%   /   7 GiB   /   B64   /   两个 2 GiB 页槽组   /   H200 + HBF 模拟',fontsize=11.7,color=gray)
axes=[fig.add_axes(r) for r in [[.09,.56,.37,.21],[.585,.56,.371,.21],[.09,.161,.37,.215],[.585,.161,.371,.215]]]
for ax,title in zip(axes,['A    有效向量带宽（GB/s）','B    每批处理周期（µs）','C    增加在途批数的边际收益','D    前端还能承担多少额外开销？']):
    ax.set_title(title,fontweight='bold',loc='left',fontsize=12.9,pad=24)
    ax.spines[['left','right','top']].set_visible(False);ax.tick_params(length=0,pad=5);ax.set_axisbelow(True)
    ax.grid(axis='y',color=line,lw=.8)
a,b,c,d=axes
series=[get('old','full'),get('old','span'),get('graph','full'),get('graph','span')]
labels=['原整页','原范围','GPU 整页','GPU 范围']
for i,(row,color) in enumerate(zip(series,[navy,teal,navy,teal])):
    h=row['useful_gbs']
    a.bar(i,h,.62,color=color,alpha=.55 if i<2 else 1)
    a.text(i,h+23,f'{h:,.0f}',ha='center',va='bottom',color=ink,fontweight='bold')
    a.text(i,h*.46,f"{int(round(row['qps'])):,}\nQPS",color='white',fontsize=10.8,ha='center',va='center',fontweight='bold')
a.set_xticks(range(4),labels);a.set_ylim(0,1380);a.set_yticks([0,500,1000,1250])
for ax in (a,d):
    ax.axhline(1000,color=red,lw=1.4,linestyle=(0,(4,3)))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
offset=np.zeros(4);x=np.arange(4)
for label,names,color in [('前端',['front_us'],navy),('其他控制',['prep_us','post_us'],'#779CB8'),('精排',['score_us'],teal),('争用和等待',['wait_us','contention_us'],amber)]:
    w=np.array([sum(r[k] for k in names)+(10 if label=='其他控制' else 0) for r in series])
    b.barh(x,w,.58,left=offset,color=color,label=label)
    if label in ('前端','精排'):
        for j,v in enumerate(w):b.text(offset[j]+v/2,j,f'{v:,.0f}',ha='center',va='center',color='white',fontweight='bold')
    offset+=w
for j,v in enumerate(offset):b.text(v+38,j,f'{v:,.0f}',va='center',fontweight='bold')
b.spines['bottom'].set_visible(False);b.set_yticks(x,labels);b.invert_yaxis();b.set_xlim(0,2920)
b.set_xticks([0,1000,2000]);b.grid(False)
b.legend(ncol=4,loc='lower left',bbox_to_anchor=(-.02,.97),fontsize=9.7,frameon=False,handlelength=1.05,columnspacing=1.05,handletextpad=.5)
for name,path,marker,color in [('整页','full','o',navy),('连续范围','span','s',teal)]:
    line1=[get('graph',path,w=w) for w in [2,3,4]]
    c.plot([r['mean_ms'] for r in line1],[r['qps'] for r in line1],marker=marker,lw=2.4,ms=6.5,label=name,color=color)
    for j,r in enumerate(line1):c.text(r['mean_ms'],r['qps']+126,f'W{j+2}',ha='center',color=color,fontsize=10.2)
    fees=[0,50,100,200,300,400]
    d.plot(fees,[get('graph',path,run='stress',fee=f)['useful_gbs'] for f in fees],color=color,marker=marker,lw=2.4,label=name,ms=6)
c.set_xlabel('平均响应时间（ms）');c.set_ylabel('QPS');c.set_ylim(32000,34950)
c.set_xlim(3.25,7.6);c.set_yticks([32000,33000,34000,34500])
c.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
d.set_ylim(935,1205);d.set_yticks([950,1000,1050,1100,1150,1200])
d.set_xlabel('每批额外的前端开销（µs）');d.set_ylabel('有效 GB/s')
for ax in (c,d):ax.legend(ncol=2,frameon=False,loc='lower right',bbox_to_anchor=(1,.956),columnspacing=1.7,fontsize=10.3)
fig.text(.066,.049,'主标定结果。A、B、D 固定 W2。有效带宽按每批唯一向量统计。红虚线为 1 TB/s，对应约 29,408 QPS。时延从准入到返回 Top-10。',color=gray,fontsize=10.5)
for ext in ('pdf','png'):fig.savefig(E/'figures'/('software.'+ext),dpi=158,bbox_inches='tight',pad_inches=.25)
