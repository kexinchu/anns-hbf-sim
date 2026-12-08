from pathlib import Path
import json,re,collections,statistics
p=Path(__file__).resolve().parent;out=[]
for f in sorted(p.glob('full-*-ledger-*.jsonl')):
 B,q0,m=map(int,re.search(r'-b(\d+)-q(\d+)-m(\d+)\.jsonl$',f.name).groups())
 if not m:continue
 pending={};delay=[];prom=[];c=collections.Counter();requests={};ready_lead=[]
 for l in f.open():
  x=json.loads(l);e=x['event'];key=x['slot'],x['page'];t=x['t_ps'];i=x['id']
  if e=='fresh_propose':pending[key]=t;c['admitted']+=1
  elif e=='admission_snapshot':
   c['global_demand_queued']+=x['id']>0;c['own_demand_queued']+=x['value']>0
   c['other_only_with_free_frames']+=x['id']>0 and x['value']==0 and x['page']>0
  elif e=='read_issue':
   requests[i]={'issue':t}
   if not x['value']:delay.append((t-pending.pop(key))/1e6);c['early_submitted']+=1
  elif e=='frame_ready':requests[i]['ready']=t
  elif e=='promote':
   if i==0:prom.append((t-pending.pop(key))/1e6);c['queued_promotions']+=1
   elif 'ready' in requests[i]:ready_lead.append((t-requests[i]['ready'])/1e6)
  elif e=='fair_grant':c['fair_grants']+=1
 out.append({'file':f.name,'B':B,'mode':m,**c,'mean_submission_delay_us':statistics.mean(delay) if delay else None,'mean_queued_promotion_delay_us':statistics.mean(prom) if prom else None,'mean_ready_lead_us':statistics.mean(ready_lead) if ready_lead else None})
(p/'queue-diagnosis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
