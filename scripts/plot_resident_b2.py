import json,pathlib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pathlib.Path(__file__).resolve().parents[1]/'gpu/evidence/resident-b2-c2-20261203'
a=json.loads((r/'ab-summary.json').read_text());v=json.loads((r/'c2-verdict.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for path,label in [('A','Native CAGRA A'),('B2','GPU-controlled B2')]:
 xs=[p for p in a if p['path']==path];axs[0].plot([p['recall'] for p in xs],[p['e2e_mean_ns']/1e6 for p in xs],'o-',label=label)
axs[0].axvline(.95,color='gray',linestyle=':',label='Recall gate');axs[0].set(xlabel='Recall@10',ylabel='Real E2E mean (ms/query)',yscale='log',title='Same SIFT1M graph / 64 queries');axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
g=v['groups'];x=list(range(5));axs[1].plot(x,[p['median_error']*100 for p in g],'o-',label='Median error');axs[1].plot(x,[p['p95_error']*100 for p in g],'s-',label='P95 error');axs[1].axhline(10,color='C0',linestyle=':',label='Median gate 10%');axs[1].axhline(20,color='C1',linestyle=':',label='P95 gate 20%');axs[1].set(xticks=x,xticklabels=[p['beam'] for p in g],xlabel='B2 beam',ylabel='Held-out prediction error (%)',ylim=(0,48),title='C2: all five settings FAIL');axs[1].legend(fontsize=8);axs[1].grid(alpha=.2)
fig.savefig(r/'results.png',dpi=160);fig.savefig(r/'results.svg')
