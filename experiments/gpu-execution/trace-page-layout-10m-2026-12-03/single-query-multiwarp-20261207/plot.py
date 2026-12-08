from pathlib import Path
import os,json
P=Path(__file__).resolve().parent/'specialized';os.environ['MPLCONFIGDIR']=str(P/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
rows=json.loads((P/'analysis.json').read_text())['summary'];modes=['A','Ac','B','C'];names=['mma','split2','split4','candidate2'];labels=['TC 1 warp','Split-K 2','Split-K 4','Candidates 2'];colors=['#e88524','#29996b','#9467bd','#c44e52'];x=np.arange(4);w=.19
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,key,title in [(axes[0],'device_change_vs_ffma_pct','Query latency vs FFMA'),(axes[1],'publish_interval_change_vs_ffma_pct','Next-publication interval vs FFMA')]:
 for j,name in enumerate(names):
  rs=[next(r for r in rows if r['mode']==m and r['kernel']==name) for m in modes];v=[r[key] for r in rs];pos=x+(j-1.5)*w
  bars=ax.bar(pos,v,w,color=colors[j],label=labels[j]);ax.bar_label(bars,fmt='%+.1f',padding=4,fontsize=8)
  if ax is axes[0]:
   lo=[r['paired_query_bootstrap_95_low_pct'] for r in rs];hi=[r['paired_query_bootstrap_95_high_pct'] for r in rs];ax.vlines(pos,lo,hi,color='black',lw=.8)
 ax.axhline(0,color='#2878b5',ls='--',lw=1);ax.set_xticks(x,['A-demand','A-cache','B','C']);ax.set_ylabel('Change (%) — lower is better');ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.margins(y=.22)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
fig.supxlabel('8 query medians, 9 repeats each; equal answers/recall and resource budget. Left whiskers: paired-query bootstrap 95%.',fontsize=9)
for ext in ['png','svg','pdf']:fig.savefig(P/('latency.'+ext),dpi=170)
