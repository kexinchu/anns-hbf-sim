"""Export-only plots from the completed conditional pilot."""
import os,json
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/page-layout-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parent/'analysis';r=json.loads((p/'results.json').read_text());rows=[x for x in r['matched'] if x['burst']==8];x=np.arange(3)
fig,ax=plt.subplots(1,3,figsize=(13,4.7));colors=['#1d6996','#edae49','#73af48','#bbbbbb']
a=ax[0];a.bar(x-.17,[z['mean_response_us']/1000 for z in rows],width=.32,label='Mean response',color=colors[0]);a.bar(x+.17,[z['makespan_us']/1000 for z in rows],width=.32,label='Burst completion',color=colors[1]);a.set_title('Latency of one 8-query burst');a.set_ylabel('Conditional time (ms)');a.legend(fontsize=8)
a=ax[1];bottom=np.zeros(3)
for key,label,c in zip(['score_service_us','merge_service_us','control_service_us'],['Distance scoring','Candidate merge','Graph control'],colors):
 vals=np.array([z[key]/1000 for z in rows]);a.bar(x,vals,bottom=bottom,label=label,color=c);bottom+=vals
a.set_title('GPU service charged to the burst');a.legend(fontsize=8)
a=ax[2];bottom=np.zeros(3)
for key,label,c in zip(['HBF_only_us','GPU_only_us','overlap_us','neither_us'],['HBF outstanding only','GPU only','HBF + GPU overlap','Neither'],colors):
 vals=np.array([z[key]/1000 for z in rows]);a.bar(x,vals,bottom=bottom,label=label,color=c);bottom+=vals
a.set_title('Non-additive burst time partition');a.legend(fontsize=7)
for a in ax:a.set_xticks(x,['A','B','C']);a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
fig.suptitle('Conditional simulation — 10M corpus, interpolated at 95.5% recall',fontsize=13)
fig.text(.02,.02,'Quality: 4096 queries. Timing: one fixed 8-query burst; no population-tail or significance claim.\nHBF outstanding includes queueing. GPU prototypes and device timing are not end-to-end calibrated.',fontsize=8)
fig.tight_layout(rect=(0,.09,1,.93));fig.savefig(p/'latency.png',dpi=180);fig.savefig(p/'latency.pdf');plt.close(fig)
