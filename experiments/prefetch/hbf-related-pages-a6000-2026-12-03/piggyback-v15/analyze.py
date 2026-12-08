import json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
old=Path('/dev/shm/hbf-fused-policy-v13-20261206')
if not old.exists():old=p.parent/'fused-policy-v13'
references={}
for k in (0,8):
 for r in map(json.loads,(old/f'validation-r0-p{k}.jsonl').open()):references[r['query'],k]=r
rows=[];summaries=[]
for B in (1,8):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}';a=[json.loads(x) for x in (p/(name+'.jsonl')).open()];b=[json.loads(x) for x in (p/(name+'-bursts.jsonl')).open()]
  assert len(a)==128 and len(b)==128//B
  for r in a:
   r['rep']=rep;r['file']=name
   assert r['B']==B and r['arrival_ps']==0 and r['latency_ps']<=r['batch_end_ps']<=r['device_drain_ps']
   assert r['pages']==r['mandatory_scored']+r['spec_scored']+r['discarded']
   assert r['spec_scored']==r['spec_committed'] and r['peak_speculative']<=64
   assert r['piggyback_pages']<=r['spec_committed'] and r['piggyback_pages']<=64*r['piggyback_jobs']
   if r['mode']!=3:assert r['piggyback_pages']==r['piggyback_jobs']==0
   if r['mode']<2:
    ref=references[r['query'],0 if r['mode']==0 else 8]
    for f in ('ids','recall','pages','demand_pages','rounds','wave_hashes'):assert r[f]==ref[f],(B,rep,r['mode'],r['query'],f)
    assert r['cancelled']==r['discarded']==r['spec_scored']==0
  for x in b:
   rr=[r for r in a if r['burst']==x['burst'] and r['mode']==x['mode']]
   assert len(rr)==B and sum(r['pages'] for r in rr)==x['reads']
   assert abs(st.mean(r['latency_ps'] for r in rr)-x['mean_response_ps'])<1
   assert max(r['latency_ps'] for r in rr)==x['batch_end_ps']
   assert x['peak_frames']<=8192 and 0<x['overlap_ps']<=min(x['GPU_busy_ps'],x['HBF_outstanding_ps'])
  rows+=a;summaries+=b
fields=['pages','demand_pages','rounds','proposed','pref_reads','promoted','cancelled','discarded','rejected','spec_scored','spec_committed','mandatory_scored','read_after_return','opportunistic_jobs','piggyback_jobs','piggyback_pages']
def summarize(a):
 out=[]
 for B in sorted({r['B'] for r in a}):
  for m in range(4):
   rr=[r for r in a if r['B']==B and r['mode']==m]
   batches={(r['file'],r['burst']):(r['batch_end_ps'],r['device_drain_ps']) for r in rr}
   d=dict(B=B,mode=m,measurements=len(rr),queries=len({r['query'] for r in rr}),mean_ms=st.mean(r['latency_ps'] for r in rr)/1e9,batch_ms=st.mean(v[0] for v in batches.values())/1e9,drain_ms=st.mean(v[1] for v in batches.values())/1e9,recall=st.mean(r['recall'] for r in rr))
   d.update({f:st.mean(r[f] for r in rr) for f in fields})
   d.update({f[:-3]+'_ms':st.mean(r[f] for r in rr)/1e9 for f in ('score_ps','merge_ps','control_ps')})
   out.append(d)
 return out
result=dict(all=summarize(rows),by_repeat={str(rep):summarize([r for r in rows if r['rep']==rep]) for rep in (0,1)},all_synchronous_paths_equal_v13=True,all_count_and_response_checks_pass=True)
result['all_mean_recall_ge_95']=all(r['recall']>=.95 for r in result['all'])
(p/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['all'],indent=2))
