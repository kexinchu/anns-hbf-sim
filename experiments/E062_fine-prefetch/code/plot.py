"""A charge sensitivity comparison with a single-price cycle decomposition."""
from common import *
import sys
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D={r['name']:r for r in rows(E/'analysis/main.csv')}
def v(n,k):return float(D[n][k])
teal='#087a71';blue='#2f5792';rust='#bf4d31';gold='#d88e2b';ink='#12263a';gray='#536880'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#ccd6df','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink})
fig,(a,b)=plt.subplots(1,2,figsize=(14.8,6.6),gridspec_kw={'width_ratios':[1.07,1.]})
fig.subplots_adjust(top=.715,bottom=.20,left=.083,right=.969,wspace=.27)
fig.text(.043,.932,'64 MiB prefetch recovers throughput, but small groups cost more',fontsize=19,weight='bold')
fig.text(.044,.864,'SPANN 93/38   /   LAION 30M   /   H200 + SG3 model   /   B64, W2   /   7 GiB   /   Recall@10 95.14%',color=gray,fontsize=11)
for ax in a,b:
    ax.tick_params(axis='y',length=0,pad=7);ax.set_axisbelow(True);ax.grid(axis='x',color='#e6ebef')
items=[('l2','L2'),('l3','L3'),('l4','L4'),('l8','L8'),('l16','L16'),('l32','L32'),('l44','L44'),('l48','L48'),('l64','L64'),('w2-5','Watermark'),('a2-5','Write load')]
y=np.arange(len(items))
a.set_yticks(y,[x[1] for x in items]);a.set_ylim(len(y)-.5,-.6)
a.axhspan(len(y)-2.5,len(y)-0.5,color='#eef7f4',zorder=0)
a.axvline(v('base','qps')/1000,c=gray,linestyle='--',lw=1.4)
a.text(v('base','qps')/1000-.06,.16,'K4/L3',ha='right',va='center',color=gray,fontsize=10)
for p,color,m,title in [('cal',blue,'o','2 µs floor'),('zero',teal,'s','Calibrated'),('nom',gold,'D','Original fees')]:
    pairs=[(j,p+'-'+suffix) for j,(suffix,label) in enumerate(items) if p+'-'+suffix in D]
    a.scatter([v(n,'qps')/1000 for _,n in pairs],[j for j,_ in pairs],s=48,marker=m,color=color,label=title,zorder=3)
a.set_xlim(37,44.8);a.set_xlabel('End-to-end throughput (thousand queries / s)',labelpad=10)
a.set_title('Fixed limits and dynamic limits by cost assumption',loc='left',pad=42,fontsize=12.5,weight='bold')
a.legend(loc='lower left',bbox_to_anchor=(-.02,1.012),frameon=False,ncol=3,fontsize=10,handletextpad=.25,columnspacing=1.3)
b.set_title('Added GPU time relative to 1 GiB groups',loc='left',pad=42,fontsize=12.5,weight='bold')
names=['cal-l48','cal-l3','cal-p3','cal-w2-5','cal-a2-5']
labels=['L48','L3','Phase','Watermark','Write load']
z=np.arange(len(names))
b.set_yticks(z,labels);b.set_ylim(len(z)-.5,-.6)
b.set_xlabel('Change in time (µs / batch), 2 µs floor',labelpad=10)
pos=np.zeros(len(z));neg=pos.copy()
for name,color,col in [('Control',blue,'control'),('Scoring',gold,'extra_score_us'),('HBM',rust,'loss_us'),('Wait',teal,'wait_us')]:
    w=np.array([v(n,col)-v('base',col) if col!='control' else v(n,'extra_pre_us')+v(n,'fee_us') for n in names])
    b.barh(z,w,height=.52,left=np.where(w>0,pos,neg),color=color,label=name)
    pos+=np.maximum(w,0);neg+=np.minimum(w,0)
for j,n in enumerate(names):
    add=-v(n,'net_saved_us');assert abs(pos[j]+neg[j]-add)<1e-5
    b.text(pos[j]+5,j,f'{add:+.1f}',va='center',fontsize=10,weight='bold')
b.axvline(0,c=ink,lw=.7);b.set_xlim(-55,240)
b.legend(loc='lower left',bbox_to_anchor=(-.025,1.012),ncol=4,frameon=False,fontsize=10,handlelength=1.3,handletextpad=.4,columnspacing=1.0)
fig.text(.044,.076,'L is the maximum number of active groups. Dynamic policies pay 50 ns per group here. Dashed line marks the original K4/L3 replay.',color=gray,fontsize=10)
fig.text(.044,.037,'The right panel uses a 2 µs control floor per extra group. Scoring excludes HBM contention. Labels give the net change in time.',color=gray,fontsize=10)
fig.savefig(E/'figures/depth-and-cost.png',dpi=180)
