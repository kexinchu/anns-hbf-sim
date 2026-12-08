import json,collections,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
ps=[json.loads(l) for l in (p/'page-diagnosis.jsonl').open()];by={(r['run'],r['mode'],r['query'],r['page']):r for r in ps}
led=json.loads((p/'ledger-proposals.json').read_text());waves=json.loads((p/'ledger-waves.json').read_text());wby={(r['run'],r['mode'],r['query'],r['wave']):r for r in waves}
# Last mandatory scoring launch in each wave, reconstructed from request events.
lastlaunch={}
for B in (1,8):
 for rep in (0,1):
  run=f'full-b{B}-r{rep}'
  for m in (2,3):
   w={}
   for l in (p.parent/f'{run}-ledger-b{B}-q144-m{m}.jsonl').open():
    r=json.loads(l)
    if r['event']=='wave_known':w[r['slot']]=r['page']
    if r['event']=='score_start':lastlaunch[run,m,144+r['slot'],w[r['slot']]]=r['t_ps']
records=[];aggregates=[]
for r in led:
 d=by[r['run'],r['mode'],r['query'],r['page']];wk=(r['run'],r['mode'],r['query'],d['proposed_commit']);deadline=wby[wk]['merge_start'];launch=lastlaunch[wk]
 if d['spec_commit']==d['proposed_commit']:cat='same_wave'
 elif r.get('reject'):cat='budget_rejected'
 elif r.get('issue',float('inf'))>deadline:cat='not_issued_by_merge'
 elif r.get('ready',float('inf'))>deadline:cat='not_visible_by_merge'
 elif r['ready']>launch:cat='ready_after_last_demand_launch'
 else:cat='ready_before_last_demand_launch_but_missed'
 records.append(dict(run=r['run'],B=r['B'],mode=r['mode'],query=r['query'],page=r['page'],optimistic_next64=d['optimistic_next64'],category=cat))
for B in (1,8):
 for m in (2,3):
  a=[r for r in records if r['B']==B and r['mode']==m];n=2*B
  for filt in (False,True):
   x=[r for r in a if r['optimistic_next64'] or not filt];c=collections.Counter(r['category'] for r in x)
   aggregates.append(dict(B=B,mode=m,only_potential64=filt,query_observations=n,pages=len(x),counts=dict(c),mean_per_query={k:v/n for k,v in c.items()}))
# Baseline I/O dispatch gates are observational witnesses, not a latency oracle.
gates=json.loads((p/'ledger-gates.json').read_text());gate_stats=[]
for B in (1,8):
 for m in (2,3):
  gs=[r for r in gates if r['B']==B and r['mode']==0];proposed=0;scored=0;early=0
  for g in gs:
   d=by.get((g['run'],m,g['query'],g['page']))
   if d:
    proposed+=1
    if d['spec_commit'] is not None:
     scored+=1;early+=d['spec_commit']<g['wave']
  gate_stats.append(dict(B=B,mode=m,baseline_gating_pages=len(gs),proposed=proposed,spec_scored=scored,committed_in_earlier_wave=early,query_observations=2*B))
# Distribution is page-weighted, only actually committed speculative pages.
timings=[]
for B in (1,8):
 for m in (2,3):
  a=[r for r in json.loads((p/'ledger-pages.json').read_text()) if r['B']==B and r['mode']==m]
  def quant(k,q):x=sorted(r[k] for r in a);return x[round((len(x)-1)*q)] if x else None
  timings.append(dict(B=B,mode=m,pages=len(a),ready_score_mean_us=(st.mean(r['ready_to_score_us'] for r in a) if a else None),ready_score_p50_us=quant('ready_to_score_us',.5),ready_score_p95_us=quant('ready_to_score_us',.95),score_commit_mean_us=(st.mean(r['score_to_commit_us'] for r in a) if a else None)))
(p/'timing-diagnosis.json').write_text(json.dumps(dict(categories=aggregates,baseline_gate_overlap=gate_stats,timing=timings),indent=2))
(p/'timing-pages.json').write_text(json.dumps(records,indent=2))
print(json.dumps(dict(categories=aggregates,baseline_gate_overlap=gate_stats,timing=timings),indent=2))
