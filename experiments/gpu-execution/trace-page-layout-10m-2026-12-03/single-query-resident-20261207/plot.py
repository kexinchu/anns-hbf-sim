import os,json,csv,statistics as st
from pathlib import Path
P=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(P/'mplcache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.loads((P/'timing_full.json').read_text());rows=[]
for mode in ['A','Ac','B','C']:
 for qi in range(8):
  for kind in ['simt','tensor']:
   z=[x for x in r if x['tag']==f'{mode}_{qi}' and x['kernel']==kind]
   for i in range(z[0]['rounds']):
    if z[0]['requests'][i]['first_read_us'] is None:continue
    rows.append(dict(mode=mode,query=qi,kernel=kind,round=i,first_read_us=st.median(x['requests'][i]['first_read_us'] for x in z),publish_us=st.median(x['requests'][i]['publish_us'] for x in z)))
with (P/'request_times_full.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
for kind,color,label in [('simt','#286aab','FP16 SIMT'),('tensor','#c25d35','FP16 Tensor Core')]:
 z=[x for x in rows if x['mode']=='B' and x['query']==0 and x['kernel']==kind];axes[0].plot([x['round'] for x in z],[x['first_read_us']/1000 for x in z],marker='o',ms=3,label=label,color=color)
 vals=[]
 for mode in ['A','Ac','B','C']:
  vals.append(st.mean(st.median(x['device_including_reset_us'] for x in r if x['tag']==f'{mode}_{q}' and x['kernel']==kind)/1000 for q in range(8)))
 offset=-.18 if kind=='simt' else .18;axes[1].bar([i+offset for i in range(4)],vals,width=.36,label=label,color=color)
axes[0].set(xlabel='Search wave (0 = entry points)',ylabel='First actual read issue (ms)',title='B, held-out query 0');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
axes[1].set(xticks=range(4),xticklabels=['A-demand','A-cache','B','C'],ylabel='GPU query latency, including reset (ms)',title='Full 10M resident page backend');axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2)
fig.savefig(P/'resident_latency.png',dpi=180);fig.savefig(P/'resident_latency.svg')
