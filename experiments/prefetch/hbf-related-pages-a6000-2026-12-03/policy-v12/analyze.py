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
selection=json.loads((p/'FROZEN_SELECTION.json').read_text());chosen=selection['selected'];rows=[];bursts=[]
for rep in range(2):
 for k in [0,1]+chosen:
  f=f'validation-r{rep}-p{k}';a=read(f+'.jsonl');assert len(a)==32
  for r in a:r['file']=f;r['rep']=rep
  rows+=a;b=read(f+'-bursts.jsonl');assert len(b)==4
  for r in b:r['file']=f
  bursts+=b
for k in [0,1]+chosen:
 for qi in range(144,176):
  a=[r for r in rows if r['k']==k and r['query']==qi];assert len(a)==2
  for f in ('ids','recall','pages','demand_pages','rounds','wave_hashes','pref_expanded','pref_referenced'):assert a[0][f]==a[1][f],(k,qi,f)
for r in rows:
 assert r['arrival_ps']==0 and 0<r['latency_ps']<=r['batch_end_ps'] and r['pages']>=r['demand_pages']
 extra=r['pages']-r['demand_pages'];assert 0<=r['pref_referenced']<=extra
 if r['k']==0:assert extra==r['pref_expanded']==r['pref_referenced']==0
 if r['k'] in (2,4):assert extra<=r['rounds']*32
 if r['k'] in (3,5,6,7):assert extra<=r['rounds']*128
 if r['k']==8:assert extra<=r['rounds']*64
 if r['k']==9:assert extra<=r['rounds']*256
for b in bursts:
 a=[r for r in rows if r['file']==b['file'] and r['burst']==b['burst']]
 assert len(a)==8 and sum(r['pages'] for r in a)==b['reads']
 assert abs(st.mean(r['latency_ps'] for r in a)-b['mean_response_ps'])<1
 assert max(r['latency_ps'] for r in a)==b['batch_end_ps']
 assert b['peak_frames']<=8192 and 0<b['overlap_ps']<=min(b['GPU_busy_ps'],b['HBF_outstanding_ps'])
summary=dict(tuning=summarize(read('tune.jsonl')),validation=summarize(rows),by_repeat={str(rep):summarize([r for r in rows if r['rep']==rep]) for rep in (0,1)},b1=summarize(read('b1-p0.jsonl')+read(f'b1-p{chosen[0]}.jsonl')),selection=selection)
(p/'summary.json').write_text(json.dumps(summary,indent=2))
(p/'checks.json').write_text(json.dumps(dict(all_repeat_searches_identical=True,all_budget_and_response_checks_pass=True,validation_measurements=len(rows),unique_validation_queries=32,independent_cpu_audit=json.loads((p/'audit.json').read_text())),indent=2))
print(json.dumps(summary['validation'],indent=2))
