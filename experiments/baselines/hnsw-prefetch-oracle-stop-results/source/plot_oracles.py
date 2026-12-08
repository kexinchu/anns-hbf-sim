import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;O=D/'report';a=json.loads((O/'aggregate.json').read_text())
names=[('ordinary','Tuned ordinary'),('instant_retuned_code','Retuned free PQ'),('proposal_oracle_code','PQ target selection oracle'),('proposal_oracle_reclaim','Target oracle + code reclaim'),('h2_code_selected_start','True next 2 waves / code kept'),('future_h2','True next 2 waves / reclaimed')]
fig,axs=plt.subplots(2,3,figsize=(15,7),layout='constrained')
for i,layout in enumerate(['gorder','porder']):
 for j,(rate,closed,key,scale,title) in enumerate([(16000,False,'p99_response_us',.001,'p99 at 16k offered (ms)'),(24000,False,'p99_response_us',.001,'p99 at 24k offered (ms)'),(24000,True,'completed_qps',.001,'32-active capacity (kQPS)')]):
  vals=[next(x for x in a if x['layout']==layout and x['rate']==rate and x['closed']==closed and x['label']==name)[key]*scale for name,_ in names]
  ax=axs[i,j];bars=ax.barh(range(len(names)),vals,color=['#66758a','#e4952a','#429aa1','#82b8ae','#5069b5','#708bcc'])
  ax.set_yticks(range(len(names)),[v for _,v in names] if j==0 else ['']*len(names));ax.invert_yaxis()
  ax.set_title(layout+' — '+title);ax.axvline(vals[0],color='#444444',linestyle='--',linewidth=1);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
  ax.set_xlim(0,max(vals)*1.18)
  for bar,val in zip(bars,vals):ax.text(val+max(vals)*.02,bar.get_y()+bar.get_height()/2,f'{val:.2f}',va='center',fontsize=9)
fig.suptitle('Conditional oracle replay | identical physical budget | oracle information/cost assumptions differ')
fig.savefig(O/'oracle_comparison.png',dpi=150);plt.close(fig)
print('plot saved')
