import json,pathlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=pathlib.Path(sys.argv[1]);rows=json.loads((root/'ab-summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
for ax,field,label in zip(axes,['e2e_mean_ms','gpu_mean_ms'],['End-to-end latency (ms/query)','Captured GPU intervals (ms/query)']):
 for path,color,name in [('A','#2471A3','A: official CAGRA'),('B','#CA6F1E','B: resident custom traversal')]:
  data=[r for r in rows if r['path']==path]
  ax.plot([r['recall'] for r in data],[r[field] for r in data],'-o',color=color,label=name)
  for r in data:
   offset=({128:(-25,14),256:(-8,30),512:(8,6)}.get(r['setting'],(-7,7)) if path=='A' else (-7,7))
   ax.annotate(str(r['setting']),(r['recall'],r[field]),xytext=offset,textcoords='offset points',fontsize=8,color=color)
 ax.set_xlabel('Recall@10 (same 64 queries)');ax.set_ylabel(label);ax.grid(alpha=.22);ax.set_xlim(.88,1.01)
axes[0].set_yscale('log');axes[0].legend(fontsize=8,loc='upper left')
axes[0].set_title('Uninstrumented, 3 passes; CPU IDs returned')
axes[1].set_title('Separate diagnostic pass; event overhead included')
fig.suptitle('SIFT1M • frozen graph • A6000 • batch=1\nLabels: A itopk / B beam; no simulator wall time',fontsize=12)
fig.savefig(root/'recall-latency.png',dpi=180);fig.savefig(root/'recall-latency.svg')
