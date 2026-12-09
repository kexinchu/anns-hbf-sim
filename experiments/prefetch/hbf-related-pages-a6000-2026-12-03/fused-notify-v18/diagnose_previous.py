import json,collections
from pathlib import Path
p=Path(__file__).resolve().parent;old=p.parent/'fresh-trigger-v17';rows=[]
for f in sorted(old.glob('full-b8-r?-ledger-*-m6.jsonl')):
 qd=collections.Counter();frames=0;counts=collections.Counter();pending={};wait=[]
 for l in f.open():
  x=json.loads(l);ev=x['event'];s=x['slot'];pg=x['page'];t=x['t_ps']
  if ev=='wave_known':qd[s]+=x['value']
  elif ev=='read_issue':
   frames+=1
   if x['value']:qd[s]-=1
   else:pending.pop((s,pg),None)
  elif ev=='promote':
   if x['value']>0:qd[s]-=1
   elif (s,pg) in pending:wait.append((t-pending.pop((s,pg)))/1e6)
  elif ev in ('score_done','spec_score_done','discard'):frames-=1
  elif ev=='fresh_propose':
   counts['admitted']+=1;pending[s,pg]=t
   if sum(qd.values())>0:
    counts['global_demand_queued']+=1
    if qd[s]==0:
     counts['only_other_queries_demand']+=1
     if frames<8192:counts['other_demand_and_free_frames']+=1
   if frames==8192:counts['no_free_frame_at_proposal']+=1
 rows.append({'file':f.name,**counts,'queued_promotions':len(wait),'mean_queued_wait_us':sum(wait)/len(wait) if wait else None})
(p/'previous-queue-diagnosis.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
