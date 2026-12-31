"""Visualize the exact receiver-busy budget and end-to-end cycle ledger."""
import sys
from common import *
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D={x['name']:x for x in rows(E/'analysis/main.csv')}
series=[('base','Full speed'),('phase2000','2.0 ns'),('guard2400w75','2.4 ns / 75% guard'),
        ('guard2400w75xpaired','Guard, paired cost'),('phase2400','2.4 ns'),('phase3200','3.2 ns'),('phase4800','4.8 ns')]
names=[k for k,v in series if k in D];labels=[v for k,v in series if k in D]
def arr(col):return np.array([float(D[k][col]) for k in names])
teal='#087f72';navy='#18507e';gray='#989fb3';red='#d3632d';ink='#12253a'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#ccd6df','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink})
fig,(a,b)=plt.subplots(1,2,figsize=(15.1,6.6),gridspec_kw={'width_ratios':[1.42,1.]})
fig.subplots_adjust(top=.75,bottom=.20,left=.154,right=.97,wspace=.065)
fig.text(.036,.924,'Where the writes go when HBF requests slow down',fontsize=20,weight='bold')
fig.text(.036,.858,'LAION 30M    /    SPANN    /    H200 + SG3 model    /    B64, W2    /    4 slots, at most 3 active    /    Recall@10 95.14%',color='#4e6479',fontsize=11)
y=np.arange(len(names))
a.set_yticks(y,labels);a.tick_params(axis='y',length=0,pad=9)
a.set_ylim(len(y)-.47,-.6);a.set_xlim(0,1000)
a.set_xlabel('Time spent writing returned pages to the GPU (µs / batch)',labelpad=10)
left=np.zeros(len(names))
for field,cc,label in [('front',teal,'Routing'),('score',navy,'Reranking'),('wait',red,'Waiting for pages'),('other',gray,'Control')]:
    vals=arr(f'rx_{field}_us')
    a.barh(y,vals,left=left,height=.6,color=cc,label=label)
    for j,w in enumerate(vals):
        if w>90 or (field=='wait' and w>50):
            a.text(left[j]+w/2,j,f'{w:.0f}',fontsize=10,weight='bold',color='white',ha='center',va='center')
    left+=vals
assert np.max(np.abs(left-11_559_448*4096/3e6/16))<1e-6
a.legend(ncol=4,loc='lower left',bbox_to_anchor=(-.01,1.015),borderaxespad=0,handlelength=1.2,
         handletextpad=.5,columnspacing=1.3,frameon=False,fontsize=10)
b.axis('off');b.set_ylim(a.get_ylim());b.set_xlim(0,1)
b.axvline(.005,c='#dae1ea',lw=1)
for j,n in enumerate(names):
    if not j%2:b.axhspan(j-.41,j+.41,xmin=.03,xmax=.995,color='#f0f5f8',zorder=0)
for pos,col,title,fmt in [(0.193,'loss_us','HBM cost',',.1f'),(.419,'wait_us','GPU wait',',.1f'),(.70,'net_saved_us','Net saved','+.2f'),(.961,'qps','QPS',',.0f')]:
    b.text(pos,1.042,title,transform=b.transAxes,ha='right',weight='bold',fontsize=10)
    for j,val in enumerate(arr(col)):
        label=format(val,fmt)
        if col=='net_saved_us' and j==0:label='—'
        cc=(teal if val>=0 else red) if col=='net_saved_us' and j else ink
        b.text(pos,j,label,ha='right',va='center',fontsize=11,color=cc,weight='bold' if col=='qps' else 'normal')
fig.text(.036,.067,'All time costs are µs per batch. Net savings include added control. A negative value means slower service than full speed.',fontsize=10,color='#496176')
fig.text(.036,.032,'Each doorbell reserves a per-page interval. Pages still issue at up to one per ns. Added control costs 2 µs/group except at baseline and paired cost.',fontsize=10,color='#496176')
fig.savefig(E/'figures/write-windows.png',dpi=175)
