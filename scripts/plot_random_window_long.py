"""Export every frozen window; diagnostic model throughput, not hardware data."""
import csv,json,pathlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'diagnosis.json').read_text());assert r['valid']
fig,axs=plt.subplots(2,1,figsize=(8,7),sharex=True)
with (p/'windows.csv').open('w',newline='') as f:
 writer=csv.writer(f,lineterminator="\n");writer.writerow(['mode','bytes','window','payload_GBps','duration_ps','mean_busy_banks','mean_outstanding'])
 for c in r['cases']:
  w=c['audit']['windows'];ax=axs[0 if c['bytes']==256 else 1]
  ax.plot(range(1,9),[v['GBps'] for v in w],marker='o',label=c['mode'])
  for i,v in enumerate(w,1):writer.writerow([c['mode'],c['bytes'],i,v['GBps'],v['duration_ps'],v['average_busy_banks'],v['average_outstanding_parents']])
for ax,size in zip(axs,[256,4096]):
 ax.set_ylabel(f'{size} B requested payload\nmodeled GB/s');ax.grid(alpha=.3);ax.legend();ax.set_xticks(range(1,9))
axs[1].set_xlabel('3072-completion window (startup retained; 128-request tail guard excluded)')
fig.suptitle('Frozen seed 271828, QD128 closed loop\nDiagnostic only; no fitting or hardware calibration')
fig.tight_layout();fig.savefig(p/'windows.png',dpi=160);plt.close(fig)
