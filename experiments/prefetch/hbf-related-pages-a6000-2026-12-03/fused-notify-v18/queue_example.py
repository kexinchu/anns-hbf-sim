"""Matched-page illustration, not a counterfactual latency estimator."""
from pathlib import Path
import json
p=Path(__file__).resolve().parent

def parse(f):
 pages={};req={};wave={};end={}
 for l in f.open():
  x=json.loads(l);s=x['slot'];pg=x['page'];ev=x['event'];t=x['t_ps'];i=x['id'];k=s,pg
  if ev=='wave_known':wave[s]=pg
  elif ev=='fresh_propose':pages[k]={'source':x['value'],'wave':wave[s],'propose_us':t/1e6}
  elif ev=='read_issue':
   req[i]=k
   if k in pages:pages[k]['issue_us']=t/1e6;pages[k]['issued_as_demand']=bool(x['value'])
  elif ev=='frame_ready' and req[i] in pages:pages[req[i]]['ready_us']=t/1e6
  elif ev=='promote' and k in pages:pages[k]['promotion_state']=x['value'];pages[k]['demand_us']=t/1e6
  elif ev=='query_done':end[s]=t/1e6
 return pages,end
out=[]
for rep in (0,1):
 old,oe=parse(p/f'full-b8-r{rep}-ledger-b8-q144-m6.jsonl');new,ne=parse(p/f'full-b8-r{rep}-ledger-b8-q144-m9.jsonl')
 common=[k for k in sorted(old.keys()&new.keys()) if old[k]['source']==new[k]['source'] and old[k]['wave']==new[k]['wave']]
 cases=[k for k in common if old[k].get('promotion_state')==0 and new[k].get('promotion_state')==3]
 out.append({'rep':rep,'common_same_source_wave_pages':len(common),'old_queued_new_ready':len(cases),'selection':'first lexicographic query/page among same-source, same-wave predictions that changed queued->ready; illustrative not a causal latency saving'})
 if cases:
  k=cases[0];out[-1].update(query=144+k[0],page=k[1],old=old[k],new=new[k],old_query_us=oe[k[0]],new_query_us=ne[k[0]])
(p/'queue-example.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
