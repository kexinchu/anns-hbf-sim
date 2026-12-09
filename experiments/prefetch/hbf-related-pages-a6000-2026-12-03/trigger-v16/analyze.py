import json,collections,statistics,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[];bursts=[]
for B in (1,8):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}'
  for line in (p/(name+'.jsonl')).open():
   r=json.loads(line);r['rep']=rep;rows.append(r)
  bursts += [json.loads(x) for x in (p/(name+'-bursts.jsonl')).open()]
assert len(rows)==512
labels={0:'none',3:'naive_piggyback',4:'top10_progress_gate',5:'deferred_parent'}
summary=[]
for B in (1,8):
 base={(r['query'],r['rep']):r for r in rows if r['B']==B and r['mode']==0}
 for m in labels:
  rs=[r for r in rows if r['B']==B and r['mode']==m];bs=[r for r in bursts if r['B']==B and r['mode']==m]
  z=dict(B=B,mode=m,rule=labels[m],n=len(rs))
  for k in ['latency_ps','pages','rounds','recall','score_ps','merge_ps','control_ps','proposed','pref_reads','promoted','spec_scored','spec_committed','piggyback_pages','rejected']:
   z[k]=statistics.mean(r[k] for r in rs)
  z['rep_latency_ms']=[statistics.mean(r['latency_ps']/1e9 for r in rs if r['rep']==j) for j in (0,1)]
  z['mean_latency_ms']=z['latency_ps']/1e9
  z['paired_delta_ms']=statistics.mean((r['latency_ps']-base[r['query'],r['rep']]['latency_ps'])/1e9 for r in rs)
  z['ids_equal_baseline']=sum(r['ids']==base[r['query'],r['rep']]['ids'] for r in rs)
  diffs=[r['rounds']-base[r['query'],r['rep']]['rounds'] for r in rs]
  z['rounds_lower_equal_higher']=[sum(d<0 for d in diffs),sum(d==0 for d in diffs),sum(d>0 for d in diffs)]
  z['burst_overlap_ms']=statistics.mean(b['overlap_ps']/1e9 for b in bs)
  z['burst_GPU_busy_ms']=statistics.mean(b['GPU_busy_ps']/1e9 for b in bs)
  assert z['recall']>=.95
  summary.append(z)
# No-prefetch search paths must agree with the preexisting audited implementation.
for B in (1,8):
 for rep in (0,1):
  old=[json.loads(x) for x in (p.parent/'hbf-piggyback-v15-20261206'/f'full-b{B}-r{rep}.jsonl').open()]
  old={r['query']:r for r in old if r['mode']==0}
  for r in rows:
   if r['B']==B and r['rep']==rep and r['mode']==0:
    for k in ['ids','pages','rounds','recall','wave_hashes']:assert r[k]==old[r['query']][k],(B,rep,r['query'],k)
(p/'summary.json').write_text(json.dumps(summary,indent=2))
for z in summary:print(z['B'],z['rule'],round(z['mean_latency_ms'],5),round(z['pages'],2),z['rounds'],z['recall'],round(z['spec_committed'],2),z['rep_latency_ms'])
