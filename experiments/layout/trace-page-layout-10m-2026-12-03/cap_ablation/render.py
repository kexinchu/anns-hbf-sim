import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/trace-layout-cache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P/'results';ev=json.loads((D/'evaluation_all.json').read_text());a=json.loads((D/'analysis.json').read_text());o=json.loads((D/'optimization_summary.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,4.7))
for name,label,color,ls in [('graph_bnp','Graph packing','#1f77b4','-'),('train_paths','Co-expansion layout','#333333','-'),('old','Old <=512 filter','#2ca02c','--'),('reserved','Reserved shared-candidate budget','#d62728',':'),('diagnostic_rank0','Rejected rank0 (diagnostic)','#9467bd','-.')]:
 rows=sorted([r for r in ev['rows'] if r['layout']==name and r['split']=='test'],key=lambda r:r['L'])
 for ax,key,ylabel in zip(axs,['pages','rounds','scored'],['Pages / query','Read waves / query','Exact vectors scored / query']):
  ax.plot([100*r['recall'] for r in rows],[r[key] for r in rows],label=label,color=color,linestyle=ls,marker='o',markersize=3);ax.set(xlabel='Recall@10 (%)',ylabel=ylabel,xlim=(92,98));ax.axvline(95,color='gray',alpha=.4);ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.suptitle('10M, width16: 4,096 fresh held-out queries; functional CPU search / logical I/O')
fig.tight_layout();fig.savefig(P/'heldout_curves.png',dpi=180);fig.savefig(P/'heldout_curves.pdf')
