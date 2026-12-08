import json,sys,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
old=Path('/dev/shm/hbf-merge-v10-20261204')
if not old.exists():old=p.parent/'merge-v10'
refs={(r['query'],r['k']):r for r in map(json.loads,(old/'native_all.jsonl').open()) if r['rep']==0}
def fingerprint(w):
 h=1469598103934665603
 for v in sorted(w):h=((h^v)*1099511628211)&((1<<64)-1)
 return h
for r in refs.values():r['wave_hashes']=[fingerprint(w) for w in r['waves']]
fields=['ids','recall','pages','demand_pages','rounds','wave_hashes']
names=sys.argv[1:] or ['primary']
out=[]
for name in names:
 rows=[json.loads(l) for l in (p/(name+'.jsonl')).open()]
 bursts=[json.loads(l) for l in (p/(name+'-bursts.jsonl')).open()]
 if name=='primary':assert len(rows)==200 and len(bursts)==25 and all(r['batch_size']==8 for r in rows)
 for r in rows:
  ref=refs[r['query'],r['k']]
  assert all(r[f]==ref[f] for f in fields),(name,r['query'],r['k'],'changed search')
  assert r['arrival_ps']==0 and r['latency_ps']<=r['batch_end_ps']
 for b in bursts:
  rs=[r for r in rows if r['burst']==b['burst'] and r['k']==b['k']]
  assert len(rs)==b['batch_size']
  assert abs(st.mean(r['latency_ps'] for r in rs)-b['mean_response_ps'])<1
  assert max(r['latency_ps'] for r in rs)==b['batch_end_ps']
  assert sum(r['pages'] for r in rs)==b['reads']
  assert b['peak_inflight_pages']<=b['peak_frames']<=8192
  assert 0<b['overlap_ps']<=min(b['GPU_busy_ps'],b['HBF_outstanding_ps'])
  if b['batch_size']==8:assert b['max_gpu_batch_queries']>=2
 out.append(dict(name=name,queries=len(rows),bursts=len(bursts),all_wave_hashes_and_answers_equal_v10=True))
(p/('check-'+ '-'.join(names).replace('/','_')+'.json')).write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
