from pathlib import Path
import gzip,json
import numpy as np
ROOT=Path(__file__).resolve().parent
S=ROOT.parent/'hnsw-layout-generalization'
records=json.load(gzip.open(ROOT/'validation_causal.json.gz','rt'))
extra=json.load(gzip.open(ROOT/'validation_frontier.json.gz','rt'))
for q,e in zip(records,extra):
 assert q['query_id']==e['query_id'];q.update(e)
rows=[]
for layout in ['gorder4096_strict','porder4096_strict']:
 pages=np.load(S/'layouts'/f'{layout}.npy')//8
 c=dict(stages=0,next_pages=0,predicted_pages=0,covered_pages=0,full=0,nonempty=0,graph_rows=0,frontier_graph_rows=0,startup_pages=0,poststartup_uncovered=0)
 for q in records:
  for t in range(len(q['demands'])-1):
   groups=q['predictions'][t][:1]+q['frontier_predictions'][t]
   pred={int(pages[v]) for group in groups for v in group};nxt=set(pages[q['demands'][t+1]].tolist())
   c['startup_pages']+=len(nxt) if t==0 else 0
   c['poststartup_uncovered']+=len(nxt-pred) if t>0 else 0
   c['stages']+=1;c['predicted_pages']+=len(pred);c['covered_pages']+=len(pred&nxt);c['next_pages']+=len(nxt)
   c['graph_rows']+=min(1,len(q['queue'][t]))+len(q['frontier_nodes'][t]);c['frontier_graph_rows']+=len(q['frontier_nodes'][t])
   if nxt:c['nonempty']+=1;c['full']+=nxt<=pred
 rows.append(dict(layout=layout,**c,coverage=c['covered_pages']/c['next_pages'],precision=c['covered_pages']/c['predicted_pages'],mean_graph_bytes=c['graph_rows']*128/c['stages'],mean_extra_graph_bytes=c['frontier_graph_rows']*128/c['stages'],mean_predicted_pages=c['predicted_pages']/c['stages']))
(ROOT/'twohop_validation_diagnosis.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
