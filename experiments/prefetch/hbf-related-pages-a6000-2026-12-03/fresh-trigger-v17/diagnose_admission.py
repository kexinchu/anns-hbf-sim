from pathlib import Path
import json,collections,re,statistics
p=Path(__file__).resolve().parent;results=[]
for f in sorted(p.glob('full-*-ledger-*.jsonl')):
 B,q0,m=map(int,re.search(r'-b(\d+)-q(\d+)-m(\d+)\.jsonl$',f.name).groups())
 if m<6:continue
 proposals={};queued_d=0;frames=0;pref_delays=[];queued_prom=[];blocked_by_d=0;active_pref=0
 for l in f.open():
  x=json.loads(l);ev=x['event'];key=x['slot'],x['page'];t=x['t_ps']
  if ev=='wave_known':queued_d+=x['value']
  elif ev=='fresh_propose':
   assert key not in proposals;proposals[key]=t;blocked_by_d+=queued_d>0
  elif ev=='read_issue':
   frames+=1
   if x['value']:queued_d-=1
   else:pref_delays.append((t-proposals[key])/1e6)
  elif ev=='promote':
   if x['value']>0:queued_d-=1
   else:queued_prom.append((t-proposals[key])/1e6)
  elif ev in ('score_done','spec_score_done','discard'):frames-=1
  assert queued_d>=0 and frames>=0
 assert queued_d==frames==0
 def mean(v):return statistics.mean(v) if v else None
 results.append({'file':f.name,'B':B,'mode':m,'admitted':len(proposals),'admitted_with_demand_queued':blocked_by_d,'issued_speculatively':len(pref_delays),'mean_proposal_to_spec_issue_us':mean(pref_delays),'promoted_while_queued':len(queued_prom),'mean_proposal_to_queued_promotion_us':mean(queued_prom)})
(p/'admission-diagnosis.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
