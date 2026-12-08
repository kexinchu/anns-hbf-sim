from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('/home/kec23008/hbf-gemm-async-2026-11-20');rows=json.loads((p/'summary.json').read_text());rows=[r for r in rows if r['job']!='best_candidate'];m=json.loads((p/'metrics_summary.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
labels=['Strong baseline','Simplified sync','Async + immediate wait','Async + overlap']
for i,r in enumerate(rows):
 g=r['stages_ms']['gemm'];ax[0].barh(i,g,color='#408d78',label='GEMM' if i==0 else None);ax[0].barh(i,r['wall_ms']-g,left=g,color='#9babc2',label='Other retrieval' if i==0 else None);ax[0].text(r['wall_ms']+.4,i,f"{r['wall_ms']:.2f} ms",va='center')
ax[0].set_yticks(range(4),labels);ax[0].invert_yaxis();ax[0].set_xlim(0,70);ax[0].set_xlabel('Full endpoint latency (ms)');ax[0].legend(loc='lower right');ax[0].set_title('B=2048: same index, memory, recall')
keys=['smsp__issue_active.avg.pct_of_peak_sustained_active','sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active','sm__warps_active.avg.pct_of_peak_sustained_active'];names=['Issue slots busy','FMA pipe active','Occupancy']
for i,k in enumerate(keys):
 for j,(n,c) in enumerate([('baseline','#408d78'),('overlap','#c78d6b')]):
  v=float(m[n][k]);ax[1].barh(i+(j-.5)*.32,v,height=.3,color=c,label=n if i==0 else None);ax[1].text(v+.5,i+(j-.5)*.32,f'{v:.1f}%',va='center',fontsize=9)
ax[1].set_yticks(range(3),names);ax[1].invert_yaxis();ax[1].set_xlim(0,100);ax[1].set_xlabel('Nsight Compute metric (%)');ax[1].legend(loc='lower right');ax[1].set_title('Fewer instructions, lower issue efficiency')
fig.savefig(p/'results.png',dpi=180)
