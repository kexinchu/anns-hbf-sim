import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/trace-layout-cache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P/'results';ev=json.loads((D/'evaluation.json').read_text());a=json.loads((D/'analysis.json').read_text());o=json.loads((D/'optimization_summary.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,4.7))
for name,label,color,ls in [('graph_bnp','Graph packing','#1f77b4','-'),('train_paths','Co-expansion','#333333','-'),('exact_old','Exact-answer / old filter','#aaaaaa',':'),('exact_reserved','Exact-answer / reserved','#bbbbbb','--'),('old','Recall gate / old filter','#2ca02c','--'),('reserved','Recall gate / reserved','#d62728','-.')]:
 rows=sorted([r for r in ev['rows'] if r['layout']==name and r['split']=='test'],key=lambda r:r['L'])
 for ax,key,ylabel in zip(axs,['pages','rounds','scored'],['Pages / query','Read waves / query','Exact vectors scored / query']):
  ax.plot([100*r['recall'] for r in rows],[r[key] for r in rows],label=label,color=color,linestyle=ls,marker='o',markersize=3);ax.set(xlabel='Recall@10 (%)',ylabel=ylabel,xlim=(92,98));ax.axvline(95,color='gray',alpha=.4);ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.suptitle('10M, width16: 4,096 fresh held-out queries; functional CPU search / logical I/O')
fig.tight_layout();fig.savefig(P/'heldout_curves.png',dpi=180);fig.savefig(P/'heldout_curves.pdf')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
pairs=['reserved_vs_old','reserved_vs_exact_reserved','old_vs_exact_old','reserved_vs_train_paths']
labels=['Recall reserved vs recall old','Recall reserved vs exact reserved','Recall old vs exact old','Recall reserved vs co-expansion']
for ax,metric,title in zip(axes,['pages','rounds'],['Pages at 95% recall','Read waves at 95% recall']):
 for y,n in enumerate(pairs):
  r=a['comparisons'][n][metric];v=100*r['relative_change'];lo,hi=[100*x for x in r['relative_ci95']];ax.plot([lo,hi],[y,y],color='#1f77b4');ax.plot(v,y,'o',color='#d62728')
 ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(len(pairs)),labels);ax.invert_yaxis();ax.set_xlabel('Relative change (%); negative means less work');ax.set_title(title);ax.grid(axis='x',alpha=.2)
fig.suptitle('Paired 95% CI; fixed layouts; interpolated recall matching');fig.tight_layout();fig.savefig(P/'matched_recall_deltas.png',dpi=180)
