import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/trace-layout-cache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent;gt=np.load(P.parent/'results/followup/gt.npz')['ids'][4096:]
def series(fn,qi):
 scores={};parents={};steps={0}
 for l in (P/fn).read_text().splitlines():
  z=l.split()
  if z[0]=='S':scores[int(z[3])]=int(z[1])
  if z[0]=='E':parents[int(z[1])]=parents.get(int(z[1]),0)+1;steps.add(int(z[1]))
 t=sorted(steps);return t,[parents.get(k,0) for k in t],[sum(scores.get(int(v),999)<=k for v in gt[qi]) for k in t]
fig,axs=plt.subplots(3,2,figsize=(13,10))
for i,qi in enumerate([3376,3,1336]):
 specs=[(f'q{qi}_graph_bnp_L80_w16.trace','Graph packing','#1f77b4','-'),(f'q{qi}_train_paths_L80_w16.trace','Trace packing','#d62728','-')]
 if qi==1336:specs.append((f'q{qi}_skip2787543_L80_w16.trace','Trace: defer node 2787543','#2ca02c','--'))
 for fn,label,c,ls in specs:
  t,pa,h=series(fn,qi);axs[i,0].plot(t,pa,color=c,linestyle=ls,marker='.',label=label);axs[i,1].step(t,h,where='post',color=c,linestyle=ls,marker='.',label=label)
 for j in [0,1]:
  axs[i,j].set_xlabel('Expansion step (0 = initial page reads)');axs[i,j].set_title(f'Query {qi}, L80, width16');axs[i,j].grid(alpha=.2);axs[i,j].legend(fontsize=8)
 axs[i,0].set_ylabel('Nodes expanded this step');axs[i,1].set_ylabel('True top-10 nodes scored so far');axs[i,1].set_ylim(-.3,10.5)
fig.suptitle('Observed trajectories; top-10 discovery is diagnostic, not a stopping rule')
fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(P/'trajectory_comparison.png',dpi=160);fig.savefig(P/'trajectory_comparison.pdf')
