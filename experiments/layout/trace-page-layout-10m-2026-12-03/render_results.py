import json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;F=P/'results'/'followup'
a=json.loads((F/'final.json').read_text());rows=[r for r in a['rows'] if r['split']=='test']
if (F/'wide.json').exists():rows+=json.loads((F/'wide.json').read_text())['rows']
styles={'original':('Original + page expansion','gray','-'),'graph_bnp':('Graph packing + page expansion','#1f77b4','-'),'train_paths':('Trace packing + page expansion','#d62728','-'),'graph_bnp_nodeonly':('Graph packing, node only','#2ca02c','-'),'graph_bnp_w16':('Graph packing, width 16','#1f77b4','--'),'train_paths_w16':('Trace packing, width 16','#d62728','--')}
fig,axes=plt.subplots(1,3,figsize=(16,4.8))
for name,(label,color,style) in styles.items():
 rs=sorted([r for r in rows if r['layout']==name],key=lambda r:r['L'])
 for ax,metric,title in zip(axes,['pages','rounds','scored'],['Pages read / query','Nonempty demand waves / query','Exact vectors scored / query']):
  ax.plot([100*r['recall'] for r in rs],[r[metric] for r in rs],label=label,color=color,linestyle=style,marker='o',markersize=3)
  ax.set(xlabel='Recall@10 (%)',ylabel=title,xlim=(92,98));ax.axvline(95,color='black',alpha=.3,linewidth=1);ax.grid(alpha=.2)
fig.suptitle('Text2Image 10M: 4,096 new held-out queries; CPU functional search, no HBF timing')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9);fig.tight_layout(rect=(0,.12,1,.93))
fig.savefig(P/'recall_cost_curves.png',dpi=180);fig.savefig(P/'recall_cost_curves.pdf')
