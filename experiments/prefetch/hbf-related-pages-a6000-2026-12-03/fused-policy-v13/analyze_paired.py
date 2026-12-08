import json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
# Reuse definitions only, without executing the prior summary writer.
s=(p/'analyze.py').read_text().split("old=p.parent/'policy-v12'")[0];exec(s)
rows=[]
for rep in (0,1):
 name=f'paired-r{rep}';a=read(name+'.jsonl');assert len(a)==64
 for k in (0,8):
  refs={r['query']:r for r in read(f'validation-r0-p{k}.jsonl')}
  for r in [x for x in a if x['k']==k]:
   for f in ('ids','recall','pages','demand_pages','rounds','wave_hashes','pref_expanded','pref_referenced'):assert r[f]==refs[r['query']][f]
 for r in a:r['file']=name;r['rep']=rep
 rows+=a
 b=read(name+'-bursts.jsonl');assert len(b)==8
 for z in b:
  q=[r for r in a if r['burst']==z['burst'] and r['k']==z['k']]
  assert len(q)==8 and sum(r['pages'] for r in q)==z['reads']
  assert abs(st.mean(r['latency_ps'] for r in q)-z['mean_response_ps'])<1
  assert max(r['latency_ps'] for r in q)==z['batch_end_ps']
summary=dict(validation=summarize(rows),by_repeat={str(rep):summarize([r for r in rows if r['rep']==rep]) for rep in (0,1)},all_paths_equal_original_v12=True)
(p/'paired-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
