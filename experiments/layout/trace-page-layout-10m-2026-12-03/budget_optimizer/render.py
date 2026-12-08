import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/trace-layout-cache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P/'results';ev=json.loads((D/'evaluation.json').read_text());a=json.loads((D/'analysis.json').read_text());o=json.loads((D/'optimization_summary.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,4.7))
for name,label,color,ls in [('graph_bnp','Graph packing','#1f77b4','-'),('train_paths','Co-expansion layout','#333333','-'),('optimized','Budget-optimized layout','#d62728','--')]:
 rows=sorted([r for r in ev['rows'] if r['layout']==name and r['split']=='test'],key=lambda r:r['L'])
 for ax,key,ylabel in zip(axs,['pages','rounds','scored'],['Pages / query','Read waves / query','Exact vectors scored / query']):
  ax.plot([100*r['recall'] for r in rows],[r[key] for r in rows],label=label,color=color,linestyle=ls,marker='o',markersize=3);ax.set(xlabel='Recall@10 (%)',ylabel=ylabel,xlim=(92,98));ax.axvline(95,color='gray',alpha=.4);ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.suptitle('10M, width16: 4,096 fresh held-out queries; functional CPU search / logical I/O')
fig.tight_layout();fig.savefig(P/'heldout_curves.png',dpi=180);fig.savefig(P/'heldout_curves.pdf')
labels=['Training queries','Evaluated affected union','Accepted affected union','Changed training stats','Changed training page sets'];vals=[100000,o['evaluated_affected_unique'],o['accepted_affected_unique'],o['actual_changed_training_queries'],a['training_page_set_changed_queries']]
fig,ax=plt.subplots(figsize=(10,4));bars=ax.barh(labels[::-1],vals[::-1],color=['#d62728','#d62728','#999999','#777777','#1f77b4']);ax.set_xlabel('Query count');ax.set_xlim(0,115000)
for b,v in zip(bars,vals[::-1]):ax.text(v+1000,b.get_y()+b.get_height()/2,str(v),va='center')
ax.set_title('Training coverage: touched by a swap is not the same as improved');fig.tight_layout();fig.savefig(P/'training_coverage.png',dpi=180)
