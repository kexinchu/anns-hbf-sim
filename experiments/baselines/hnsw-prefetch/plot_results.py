from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parent
a=json.loads((R/'analysis.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
labels=['Demand only','Ordinary prefetch','Page overlap ranking','Queue-visible oracle','Two-hop-visible oracle','Full-future oracle']
colors=['#666666','#3178b5','#47a78f','#c9a04a','#c57d39','#ae4d49']
for ax,layout in zip(axes,['gorder','porder']):
    r=a[layout];s=r['summary'];o=r['oracle']
    times=[s['none']['time_us'],s['ordinary']['time_us'],s['proposed']['time_us'],o['queue_visible']['time_us'],o['twohop_visible']['time_us'],o['fullfuture']['time_us']]
    bars=ax.barh(np.arange(6),times,color=colors)
    ax.set_yticks(np.arange(6),labels);ax.invert_yaxis();ax.set_xlim(0,260)
    ax.set_xlabel('Modeled query I/O wait (microseconds)');ax.set_title(layout.capitalize()+' / untouched 1,024 queries')
    ax.axvline(o['lower_bound_mean_us'],color='#444',ls=':',label='Relaxed oracle lower bound')
    ax.legend(loc='lower right',frameon=False,fontsize=8)
    for bar,t in zip(bars,times):ax.text(t+2,bar.get_y()+bar.get_height()/2,f'{t:.1f}',va='center',fontsize=9)
    ax.spines[['right','top']].set_visible(False)
fig.suptitle('Fixed HNSW answers; 2 bank slots; 1 MiB host cache; all issued reads charged',fontsize=12)
fig.savefig(R/'latency_comparison.png',dpi=180)
fig.savefig(R/'latency_comparison.pdf')
