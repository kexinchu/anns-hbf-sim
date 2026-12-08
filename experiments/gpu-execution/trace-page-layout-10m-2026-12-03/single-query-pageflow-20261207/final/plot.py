import os
from pathlib import Path
p=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(p/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
rows=list(csv.DictReader((p/'summary.csv').open()));names=['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc'];labels=['FFMA','split4','Page teams / FFMA','Page teams / TC','Page flow / FFMA','Page flow / TC']
f,axes=plt.subplots(1,2,figsize=(14,5));modes=['A','Ac','B','C'];x=np.arange(4)
for j,(n,l) in enumerate(zip(names,labels)):
 r=[next(r for r in rows if r['mode']==m and r['kernel']==n) for m in modes]
 for ax,key,scale in [(axes[0],'device_including_reset_us',.001),(axes[1],'publish_interval_us',1)]:ax.bar(x+(j-2.5)*.13,[float(a[key])*scale for a in r],.13,label=l)
for ax in axes:ax.set_xticks(x,['A-demand','A-cache','B','C']);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Device query latency (ms)');axes[1].set_ylabel('Mean request publication interval (us)');axes[0].legend(fontsize=8);f.suptitle('Single query: equal budget, 8 queries x 9 repeats; real GDDR6, not physical HBF');f.tight_layout()
for ext in ['png','svg','pdf']:f.savefig(p/f'latency.{ext}',dpi=160)
