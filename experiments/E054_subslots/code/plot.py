"""Plot the fully calibrated sweep only; named controls and fee pressure stay in main.csv."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]/"build/tier-frontier/plot-lib"))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import *
R={r['name']:r for r in rows(E/'analysis/main.csv')}
def v(a,key):return float(R[a][key])
def arr(names,key):return np.array([v(a,key) for a in names])
teal='#087a71';gold='#d88a23';rust='#be503a';slate='#385577';ink='#16273b'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#c9d2dc','axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'text.color':ink})
fig,(a,b)=plt.subplots(1,2,figsize=(14.2,5.7),gridspec_kw={'width_ratios':[1.05,1]})
fig.subplots_adjust(top=.76,bottom=.20,left=.078,right=.965,wspace=.34)
fig.text(.045,.925,'Smaller slots need a limit on outstanding groups',weight='bold',fontsize=20)
fig.text(.046,.856,'LAION 30M    /    SPANN 93 + 38    /    H200 + SG3 model    /    B64, W2    /    4 GiB receive pool    /    Recall@10 = 95.14%',color='#54687d',fontsize=11)
names=['fit320','k3','k4','k8','k16','k32'];x=np.arange(6)
a.set_title('Useful bandwidth at the same recall',loc='left',weight='bold',fontsize=13,pad=12)
a.set_axisbelow(True);a.grid(axis='y',color='#e6eaf0')
a.axhline(v('fit320','useful_GBs'),c='#657385',lw=1.1,ls='--')
a.plot(x,arr(names,'useful_GBs'),'-o',color=rust,lw=2.2,markersize=6,label='All slots available')
a.scatter([0],[v('fit320','useful_GBs')],c=slate,s=65,zorder=4)
for i,n in [(2,'k4l3'),(3,'k8l3')]:
    z=v(n,'useful_GBs');a.plot([i,i],[v(names[i],'useful_GBs'),z],c=teal,ls=':',lw=1.4)
    a.scatter(i,z,s=65,marker='D',c=teal,zorder=5,label='At most 3 groups' if i==2 else '')
    a.annotate(f'{z:,.1f}',(i,z),xytext=(0,10),textcoords='offset points',ha='center',color=teal,weight='bold')
a.text(5.16,v('fit320','useful_GBs')+5,'E053',ha='right',fontsize=10,color=slate)
a.set_ylim(1775,1967);a.set_xlim(-.25,5.23);a.set_xticks(x,['2*','3','4','8','16','32'])
a.set_ylabel('Useful bandwidth (GB/s)');a.set_xlabel('Physical slots in the replay')
a.legend(loc='upper right',bbox_to_anchor=(1.01,.755),frameon=False,fontsize=10)
b.set_title('GPU time per batch relative to E053',loc='left',weight='bold',fontsize=13,pad=12)
samples=['k4','k8','k4l3','k8l3','k8l2'];y=np.arange(len(samples))
b.set_yticks(y,['4 / 4','8 / 8','4 / 3','8 / 3','8 / 2'])
b.set_ylim(4.65,-.65);b.set_ylabel('Slots / group limit')
b.set_axisbelow(True);b.grid(axis='x',color='#e6eaf0');b.axvline(0,c=ink,lw=.7)
pos=np.zeros(len(samples));neg=pos.copy()
for key,cc,title in [('wait_us',teal,'GPU wait'),('contention_us',rust,'HBM contention'),('other',gold,'Scoring + control')]:
    def cost(n):return v(n,key) if key!='other' else v(n,'control_us')+v(n,'base_us')
    widths=np.array([cost(s)-cost('fit320') for s in samples])
    b.barh(y,widths,left=np.where(widths>=0,pos,neg),height=.49,color=cc,label=title)
    pos+=np.maximum(0,widths);neg+=np.minimum(0,widths)
for j,s in enumerate(samples):
    total=v(s,'cycle_us')-v('fit320','cycle_us')
    b.text(pos[j]+2.5,j,f'{total:+.1f}',va='center',weight='bold',fontsize=10)
b.set_xlim(-28,121);b.set_xlabel('Change in time (µs / batch)')
b.legend(loc='upper right',bbox_to_anchor=(1,.49),frameon=False,fontsize=10)
fig.text(.045,.045,'* E053 uses a 1.25 GiB first group and two 2 GiB slots. Labels on the right show net time changes. Negative values save time.',fontsize=10,color='#526478')
fig.savefig(E/'figures/subslots.png',dpi=185)
