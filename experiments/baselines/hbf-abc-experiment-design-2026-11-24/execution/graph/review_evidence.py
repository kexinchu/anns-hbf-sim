"""Incremental saved graph-output audit. No GPU/search execution."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
ROOT=Path(__file__).resolve().parent;revision=ROOT/'revisions/formal-v5'
gtfile=ROOT.parent/'shared/gt-v3/exact_l2_ids.npy';gt=np.load(gtfile)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((revision/'sha256.json').read_text())
for f,h in manifest.items():assert sha(revision/f)==h
path=ROOT/'REVIEW.json';out=json.loads(path.read_text()) if path.exists() else dict(scope='Incremental independent artifact audit; GPU128 and CPU4096 kept separate; no GPU job',gpu_cases={},cpu_cases={},pending=[])
for case in sorted((ROOT/'formal-suite-v5').glob('*')):
 if not case.is_dir() or not (case/'summary.json').exists():continue
 sfile=case/'summary.json';summary_hash=sha(sfile)
 if case.name in out['gpu_cases']:
  assert out['gpu_cases'][case.name]['summary_sha256']==summary_hash,'Previously audited result changed'
  continue
 s=json.loads(sfile.read_text());cfg=s['config'];n=cfg['count'];lo=cfg['offset'];ready=cfg['ready']
 assert s['actual_gpu_measurement'] and s['model_compute_valid']
 assert not s['strong_kernel_baseline'] and not s['hbf_performance_claim_allowed']
 for name,h in s['source_sha256'].items():assert h==manifest[('model/' if name=='hbf_model.py' else 'graph/')+name]
 assert s['ground_truth_sha256']==sha(gtfile)
 ans=np.load(case/'answers.npy');dist=np.load(case/'distances.npy');assert ans.shape==dist.shape==(n,10)
 assert np.all((ans>=0)&(ans<10_004_480)) and all(len(set(row))==10 for row in ans)
 assert np.isfinite(dist).all() and np.all(np.diff(dist,axis=1)>=0)
 assert hashlib.sha256(ans.tobytes()).hexdigest()==s['answers_sha256']
 rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+n])]);assert abs(float(rec.mean())-s['recall_at_10'])<1e-12
 assert len(s['windows'])==(n+ready-1)//ready
 assert [q for w in s['windows'] for q in w['query_ids']]==list(range(lo,lo+n))
 assert s['warmup_query_range']==[0,ready] and s['payload_cache']['initially_valid_objects']==0
 assert s['storage_bytes']<=2*10_004_480*512*4
 peaks=[w['conservative_peak_budget_bytes'] for w in s['windows']+s['warmup_metrics']]
 assert max(peaks)<=8*1024**3
 assert s['peak_gpu_pool_and_native_bytes']+64*1024**2+10_004_480*4<=8*1024**3
 clocks={'L3':0,'P3':0};reads=collections.Counter();bytes_by_model=collections.Counter();phase_times={k:{} for k in clocks};phase_ids=set();gpu_ps=0;gpu_ms=0.;events=collections.Counter();cache_entries=0;algorithm_reads=0
 with (case/'timeline.jsonl').open() as f:
  for line in f:
   r=json.loads(line);events[r['type']]+=1
   if r['type']=='gpu_phase':
    pid=r['phase_id'];assert pid not in phase_ids;phase_ids.add(pid)
    dt=int(round(r['gpu_ms']*1e9));gpu_ps+=dt;gpu_ms+=r['gpu_ms']
    for mode in clocks:clocks[mode]+=dt;phase_times[mode][pid]=clocks[mode]
   elif r['type']=='window_read_barrier':
    mode=r['model'];assert r['submit_ps']==clocks[mode] and r['complete_ps']>=r['submit_ps']
    reads[mode]+=r['complete_ps']-r['submit_ps'];clocks[mode]=r['complete_ps']
    bytes_by_model[mode]+=r['rounded_destination_bytes'];assert len(r['queries'])<=ready
   elif r['type']=='cache_classification':
    for mode in clocks:assert r['address_known_ps'][mode]<=r['miss_decision_ready_ps'][mode]<=clocks[mode]
    assert 0<=r['miss_objects']<=r['requested_objects'];cache_entries+=1
   elif r['type']=='algorithm_read':
    for mode in clocks:assert r['original_address_known_ps'][mode]==phase_times[mode][r['dependency_phase']]<=clocks[mode]
    algorithm_reads+=1
 assert phase_ids==set(range(1,len(phase_ids)+1))
 assert abs(sum(w['gpu_event_ms'] for w in s['windows'])-gpu_ms)<1e-6
 for mode,m in s['models'].items():
  assert m['now_ps']==clocks[mode]==gpu_ps+reads[mode]
  assert m['counters'].get('delivery_bytes',0)==bytes_by_model[mode]
  assert m['config']['link_bytes_s']==3_000_000_000_000 and not m['performance_ready'] and not m['hardware_calibrated']
 assert sum(w['actual_union_delivery_bytes'] for w in s['windows'])==bytes_by_model['P3']==bytes_by_model['L3']
 out['gpu_cases'][case.name]=dict(summary_sha256=summary_hash,source_revision='formal-v5',unique_queries=n,query_start=lo,recall=float(rec.mean()),query_SE=float(rec.std(ddof=1)/np.sqrt(n)),all_outputs_valid=True,clock_identity_exact=True,gpu_stage_envelope_ms=gpu_ms,read_completion_path_ms={k:v/1e9 for k,v in reads.items()},conditional_completion_ms={k:v/1e9 for k,v in clocks.items()},actual_delivery_bytes=bytes_by_model['P3'],sense_activation_bytes=s['models']['P3']['counters'].get('sense_bytes',0),maximum_conservative_budget_bytes=max(peaks),RMM_peak_bytes=s['peak_gpu_pool_and_native_bytes'],timeline_counts=dict(events),source_and_GT_hashes_verified=True,cache_declared_cold_after_training_warmup=True,full_event_scope=s['full_event_scope'],GPU_detailed_trace_pending=s['full_event_scope'] is None)
 print('checked',case.name,flush=True)
out['pending']=[] if all((ROOT/name).exists() for name in ['REVIEW_CPU.json','REVIEW_TRACES.json','REVIEW_PROFILES.json']) and len(out['gpu_cases'])==18 else ['Independent supplements or all 18 captures not yet complete']
out['completed_cases_pass']=True
path.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
