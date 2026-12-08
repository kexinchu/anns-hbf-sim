import json,statistics,collections,re
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
rows=[]
for f in sorted(p.glob('full-b?-r?.jsonl')):
 for line in f.open():
  x=json.loads(line);x['rep']=int(f.stem[-1]);rows.append(x)
summary={};comparisons={}
for B in (1,8):
 for mode in (0,3,6,7):
  a=[x for x in rows if x['B']==B and x['mode']==mode]
  if not a:continue
  d={'n':len(a)}
  for field in ['latency_ps','pages','demand_pages','rounds','recall','score_ps','merge_ps','control_ps','signal_cost_ps','signals','proposed','pref_reads','promoted','ready_hits','inflight_hits','rereads','discarded','rejected','spec_scored']:
   d[field]=float(np.mean([x[field] for x in a]))
  if mode>=6:
   d['queued_promotions']=d['promoted']-d['ready_hits']-d['inflight_hits']
   d['physically_speculative_reads']=d['pref_reads']-d['queued_promotions']
   d['issued_prediction_reuse']=(d['ready_hits']+d['inflight_hits'])/d['physically_speculative_reads'] if d['physically_speculative_reads'] else None
  d['p50_ms']=float(np.percentile([x['latency_ps']/1e9 for x in a],50));d['p95_ms']=float(np.percentile([x['latency_ps']/1e9 for x in a],95))
  d['repeat_mean_ms']={rep:float(np.mean([x['latency_ps']/1e9 for x in a if x['rep']==rep])) for rep in (0,1)}
  summary[f'B{B}_m{mode}']=d
 baseline={(x['query'],x['rep']):x for x in rows if x['B']==B and x['mode']==0}
 for mode in (3,6,7):
  a=[x for x in rows if x['B']==B and x['mode']==mode];diff=collections.defaultdict(list)
  for x in a:
   if (x['query'],x['rep']) in baseline:diff[x['query']].append((x['latency_ps']-baseline[x['query'],x['rep']]['latency_ps'])/1e9)
  if not diff:continue
  v=np.array([np.mean(t) for t in diff.values()]);rng=np.random.default_rng(20261206);boot=np.mean(rng.choice(v,(10000,len(v)),replace=True),axis=1)
  comparisons[f'B{B}_m{mode}']={'paired_delta_ms':float(v.mean()),'query_cluster_bootstrap95_ms':np.percentile(boot,[2.5,97.5]).tolist(),'query_win_fraction':float(np.mean(v<0))}
# First burst only. Future demand is an offline label, never an online feature.
ledgers=[]
for f in sorted(p.glob('full-*-ledger-*.jsonl')):
 B,q0,mode=map(int,re.search(r'-b(\d+)-q(\d+)-m(\d+)\.jsonl$',f.name).groups())
 if mode<6:continue
 req={};promoted=[];GPU=0;read_credit=0;last=0;uncovered=0
 for line in f.open():
  x=json.loads(line);ev=x['event'];i=x['id'];t=x['t_ps'];dt=t-last
  if read_credit and not GPU:uncovered+=dt
  last=t
  if ev in ('gpu_batch_start','control_batch_start'):GPU=1
  if ev in ('gpu_batch_done','control_batch_done'):GPU=0
  if ev=='read_issue':req[i]={'issue':t,'pref':not x['value']};read_credit+=1
  elif ev=='read_done':read_credit-=1
  elif ev=='frame_ready':req[i]['ready']=t
  elif ev=='promote' and i:
   z=req[i];promoted.append({'issue_lead_us':(t-z['issue'])/1e6,'ready_margin_us':(t-z['ready'])/1e6 if 'ready' in z else None,'state':x['value']})
 ready=[z['ready_margin_us'] for z in promoted if z['ready_margin_us'] is not None]
 ledgers.append({'file':f.name,'B':B,'mode':mode,'promotions':len(promoted),'mean_issue_lead_us':float(np.mean([z['issue_lead_us'] for z in promoted])) if promoted else None,'ready_fraction':len(ready)/len(promoted) if promoted else None,'mean_ready_margin_us':float(np.mean(ready)) if ready else None,'HBF_outstanding_GPU_idle_ms':uncovered/1e9})
proposal_overlap=[]
for f in sorted(p.glob('full-b?-r?-waves.jsonl')):
 sets=collections.defaultdict(set)
 for line in f.open():
  z=json.loads(line)
  if z['event']=='fresh_signal':sets[z['query'],z['mode']].update(z['pages'])
 for q in sorted({q for q,m in sets}):
  a,b=sets[q,6],sets[q,7];proposal_overlap.append({'file':f.name,'query':q,'immediate':len(a),'delayed':len(b),'jaccard':len(a&b)/len(a|b) if a|b else 1.0})
obj={'proposal_overlap':proposal_overlap,'summary':summary,'paired':comparisons,'first_burst_timing':ledgers,'limits':'32 historical queries, two repeats; bootstrap clusters queries, cannot capture long-term hardware drift; ledger timing first burst only'}
(p/'summary.json').write_text(json.dumps(obj,indent=2));print(json.dumps(obj,indent=2))
