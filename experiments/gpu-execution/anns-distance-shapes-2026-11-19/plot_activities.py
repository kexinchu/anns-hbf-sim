import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
P=Path('/dev/shm/kec23008-anns-distance-shapes-20261119')
d=json.loads((P/'activity/activity_comparison.json').read_text())['activity_rows']
keys=['fused_distance_and_local_top10','layout_conversion_and_norms','candidate_matrix','distance','local_top10','dot_to_exact_distance_keys','global_merge']
colors=['#147d92','#e8a33d','#3d67b0','#3d67b0','#49a475','#986ab4','#929aa5']
fig,axes=plt.subplots(1,2,figsize=(13.6,4.8),gridspec_kw={'width_ratios':[1.18,1]})
groups=[[("Fused DP4A + top10",'bigann-activity/fuseddp256/'),('Coalesced integer distance','bigann-activity/warp/'),('FP16 batched GEMM','bigann-activity/batched_f16/'),('FP32 grouped GEMM','bigann-activity/grouped_f32/')],[('Padded batched GEMM','t2i/activity_bucketed_1024_b1024'),('Exact-shape grouped GEMM','t2i/activity_grouped_fast_1024_b1024')]]
for ax,group,title in zip(axes,groups,['BIGANN rerank | B=128, R=20,000','T2I full-list scan | B=1024']):
 for y,(label,prefix) in enumerate(group):
  row=next(r for r in d if r['file'].startswith(prefix));c=row['categories_kernel_duration_sum_ms'];left=0
  for key,color in zip(keys,colors):
   value=c.get(key,0)
   if value:ax.barh(y,value,left=left,color=color,height=.58)
   left+=value
  ax.text(left+(.07 if len(group)==4 else .35),y,f'{left:.2f}',va='center',fontsize=10)
 ax.set_yticks(range(len(group)),[g[0] for g in group],fontsize=10);ax.invert_yaxis()
 ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=14)
 ax.set_xlabel('Sum of measured kernel activities (ms)',fontsize=10)
 ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#e6e9ed');ax.set_xlim(0,7.7 if len(group)==4 else 56)
legend=[('Fused distance + local top10',colors[0]),('Conversion + norms',colors[1]),('Distance / matrix',colors[2]),('Local top10',colors[4]),('Distance keys',colors[5]),('Final merge',colors[6])]
fig.legend(handles=[Patch(facecolor=c,label=l) for l,c in legend],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.055),fontsize=10)
fig.text(.02,.015,'CUPTI diagnostics on real batches; no H2D/storage. T2I route/setup excluded here. Activity sums are not endpoint wall time or hardware utilization.',fontsize=9,color='#4f5660')
fig.subplots_adjust(left=.17,right=.97,top=.87,bottom=.29,wspace=.62)
fig.savefig(P/'gpu_phase_times.png',dpi=180);fig.savefig(P/'gpu_phase_times.pdf');print(P/'gpu_phase_times.png')
