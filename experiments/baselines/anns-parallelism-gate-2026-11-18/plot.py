import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';s=json.loads((OUT/'summary.json').read_text());m=json.loads((OUT/'model.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(12,8));colors=plt.cm.viridis(np.linspace(0,1,7));widths=[1,2,4,8,16,32,64]
for w,color in zip(widths,colors):
 a=[r for r in s['native'] if r['beam']==w];axes[0,0].plot([r['concurrency'] for r in a],[r['qps'] for r in a],'-o',label=f'beam {w}',color=color)
axes[0,0].set(xlabel='Concurrent native queries',ylabel='Measured QPS',title='Real DEEP10M / SSD: same recall target');axes[0,0].set_xscale('log',base=2);axes[0,0].legend(ncol=2,fontsize=8)
a=[r for r in s['native'] if r['concurrency']==1];axes[0,1].bar([str(r['beam']) for r in a],[r['requests_per_query'] for r in a],color=colors);axes[0,1].set(xlabel='Beam width',ylabel='Actual 4KiB requests / query',title='Work inflation after complexity calibration')
for w,color in [(1,colors[0]),(4,colors[2]),(16,colors[4])]:
 a=[r for r in s['service'] if r['beam']==w];axes[1,0].plot([r['arrival_rate'] for r in a],[r['p99_ms'] for r in a],'-o',color=color,label=f'beam {w}')
axes[1,0].set(xlabel='Offered Poisson queries / second',ylabel='Measured response p99 (ms)',title='8-worker serving (separate fixed memory budget)');axes[1,0].legend()
for w,color in zip(widths,colors):
 a=[r for r in m['rows'] if r['width']==w and r['concurrency']==64 and r['sense_us']==2.73 and not r['observed_control_gaps']];a.sort(key=lambda r:r['bandwidth_GBs']);axes[1,1].plot([r['bandwidth_GBs'] for r in a],[r['qps']/1000 for r in a],'-o',label=f'beam {w}',color=color)
axes[1,1].set(xlabel='Hypothetical total link bandwidth (GB/s)',ylabel='Modeled kQPS',title='MODEL ONLY: 64 active, 2.73us, zero CPU gaps');axes[1,1].set_xscale('log',base=2)
for ax in axes.ravel():ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'parallelism_gate.png',dpi=170)
