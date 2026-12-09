import json,statistics as st,collections,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
names={0:'none',1:'per-anchor1',2:'global32',3:'global128',4:'rank32',5:'rank128',6:'early-rank128',7:'scaled-rank128',8:'top-parent1',9:'top-parent4'}
def read(name):return [json.loads(s) for s in (p/name).open()]
def summarize(rows):
 out=[]
 for k in sorted({r['k'] for r in rows}):
  a=[r for r in rows if r['k']==k]
  batches={}
  for r in a:batches[r.get('file',''),r['burst']]=r['batch_end_ps']
  extra=sum(r['pages']-r['demand_pages'] for r in a)
  out.append(dict(policy=k,name=names[k],n=len(a),unique_queries=len({r['query'] for r in a}),mean_response_ms=st.mean(r['latency_ps'] for r in a)/1e9,batch_ms=st.mean(batches.values())/1e9,recall=st.mean(r['recall'] for r in a),pages=st.mean(r['pages'] for r in a),extra_pages=extra/len(a),rounds=st.mean(r['rounds'] for r in a),score_ms=st.mean(r['score_ps'] for r in a)/1e9,merge_ms=st.mean(r['merge_ps'] for r in a)/1e9,control_ms=st.mean(r['control_ps'] for r in a)/1e9,pref_later_reference_fraction=sum(r['pref_referenced'] for r in a)/extra if extra else None,pref_expanded_nodes=st.mean(r['pref_expanded'] for r in a)))
 return out
old=p.parent/'policy-v12'
if Path('/dev/shm/hbf-policy-v12-20261206').exists():old=Path('/dev/shm/hbf-policy-v12-20261206')
rows=[]
for rep in (0,1):
 for k in (0,8):
  name=f'validation-r{rep}-p{k}'
  a=read(name+'.jsonl');b=[json.loads(x) for x in (old/(name+'.jsonl')).open()]
  assert len(a)==len(b)==32
  refs={r['query']:r for r in b}
  for r in a:
   for f in ('ids','recall','pages','demand_pages','rounds','wave_hashes','pref_expanded','pref_referenced'):assert r[f]==refs[r['query']][f],(rep,k,r['query'],f)
   r['file']=name;r['rep']=rep
  rows+=a
for k in (0,8):
 for qi in range(144,176):
  a=[r for r in rows if r['k']==k and r['query']==qi]
  for f in ('ids','recall','pages','rounds','wave_hashes'):assert a[0][f]==a[1][f]
summary=dict(validation=summarize(rows),by_repeat={str(rep):summarize([r for r in rows if r['rep']==rep]) for rep in (0,1)},b1=summarize(read('b1-p0.jsonl')+read('b1-p8.jsonl')))
(p/'summary.json').write_text(json.dumps(summary,indent=2))
(p/'checks.json').write_text(json.dumps(dict(all_128_measured_searches_equal_unfused_v12=True,all_repeated_paths_equal=True,independent_CPU_audit=json.loads((p/'audit.json').read_text())),indent=2))
print(json.dumps(summary,indent=2))
