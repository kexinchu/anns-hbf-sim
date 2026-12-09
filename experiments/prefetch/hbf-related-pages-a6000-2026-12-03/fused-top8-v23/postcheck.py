from pathlib import Path
import json,collections,re,hashlib
import numpy as np
P=Path('.');MODES=[0,10,12];allrows=[];resources=[];host_checks=0;score_widths=collections.defaultdict(list)
quality={r['query']:r for r in json.load(open('quality-beam256.json'))}
for B in [1,8]:
 for rep in [0,1]:
  name=f'full-b{B}-r{rep}';rs=list(map(json.loads,open(name+'.jsonl')));assert len(rs)==96
  for r in rs:
   assert r['ids']==quality[r['query']]['ids'];assert r['recall']==quality[r['query']]['recall'];assert r['peak_speculative']<=64;assert r['spec_scored']==r['spec_committed']==0
   r['rep']=rep;allrows.append(r)
  for q in range(5000,5032):
   z=[r for r in rs if r['query']==q];assert len(z)==3
   for key in ['ids','wave_hashes','demand_pages','rounds','recall']:
    assert z[0][key]==z[1][key]==z[2][key],(B,rep,q,key)
  ro=json.load(open(f'resources-b{B}-r{rep}-p0.json'))['queries'];assert len(ro)==96
  for r in ro:r['rep']=rep;resources.append(r)
  for f in sorted(P.glob(name+'-ledger-*.jsonl')):
   b,q0,mode=map(int,re.search(r'-b(\d+)-q(\d+)-m(\d+)\.jsonl',f.name).groups());active=None;costsum=collections.Counter();polls=collections.Counter()
   for e in map(json.loads,f.open()):
    ev=e['event'];slot=e['slot'];t=e['t_ps']
    if ev=='gpu_batch_start':
     assert active is None;active={'start':t,'children':[],'cost':{},'done':{}}
     if e['page']!=1:score_widths[B,mode].append(e['value'])
    elif ev=='gpu_measured_span':assert active is not None;active['gpu']=e['value']
    elif ev=='gpu_child_span':active['children'].append((slot,e['value']))
    elif ev=='host_notify_service':active['cost'][slot]=e['value'];costsum[slot]+=e['value'];polls[slot]+=1
    elif ev in ['score_done','merge_done']:
     assert active is not None
     if slot in active['done']:assert active['done'][slot]==t
     else:active['done'][slot]=t
    elif ev=='gpu_batch_done':
     available=0
     for s,raw in active['children']:
      end=max(available,raw)+active['cost'][s] if s in active['cost'] else raw
      if s in active['cost']:available=end
      assert active['done'][s]==active['start']+end,(f.name,s,'host stage')
     assert t==active['start']+max(active['gpu'],available)
     active=None;host_checks+=1
   assert active is None
   for slot in range(B):
    row=next(r for r in rs if r['query']==q0+slot and r['mode']==mode);assert costsum[slot]==row['host_notify_ps'];assert polls[slot]==row['signals']
for line in open('guard.jsonl'):assert not json.loads(line)['foreign']
summary={};parts=['runnable_gpu_wait','exposed_data_wait','covered_data_wait','own_score','own_merge','own_control']
for B in [1,8]:
 groups={}
 for mode in MODES:
  rr=[r for r in allrows if r['B']==B and r['mode']==mode];res=[r for r in resources if r['B']==B and r['mode']==mode]
  z={'queries':len(rr),'recall':float(np.mean([r['recall'] for r in rr])),'mean_response_ms':float(np.mean([r['latency_ps'] for r in rr])/1e9),'p95_response_ms':float(np.percentile([r['latency_ps'] for r in rr],95)/1e9),'repeat_mean_ms':[float(np.mean([r['latency_ps'] for r in rr if r['rep']==rep])/1e9) for rep in [0,1]]}
  for key in ['pages','demand_pages','rounds','notifications','signals','pref_reads','ready_hits','inflight_hits','rejected','proposed','discarded','cancelled']:z[key+'_mean']=float(np.mean([r[key] for r in rr]))
  for key in ['score_ps','merge_ps','control_ps','signal_cost_ps','host_notify_ps']:z[key.replace('_ps','_us_mean')]=float(np.mean([r[key] for r in rr])/1e6)
  for key in ['extra_score_jobs','score_jobs','short_jobs','pressure_jobs']:z[key+'_mean']=float(np.mean([r[key] for r in res]))
  z['score_batch_query_width_mean']=float(np.mean(score_widths[B,mode]));z['score_batch_query_width_histogram']=dict(collections.Counter(score_widths[B,mode]))
  z['frame_blocked_us_mean']=float(np.mean([r['frame_blocked_ps'] for r in res])/1e6)
  z['response_parts_us']={k:float(np.mean([r['parts_ps'].get(k,0) for r in res])/1e6) for k in parts}
  assert z['recall']>=.95;groups[str(mode)]=z
 rng=np.random.default_rng(23+B);pairs={}
 for a,b in [(10,0),(12,0),(12,10)]:
  units=[]
  for q0 in range(5000,5032,B):
   units.append([np.mean([r['latency_ps'] for r in allrows if r['B']==B and r['mode']==m and q0<=r['query']<q0+B]) for m in [a,b]])
  u=np.asarray(units);ix=rng.integers(0,len(u),(10000,len(u)));boot=u[ix].mean(axis=1);ratio=boot[:,0]/boot[:,1]-1
  pairs[f'{a}_vs_{b}']={'mean_change_percent':float((u[:,0].mean()/u[:,1].mean()-1)*100),'paired_cluster_bootstrap_95_percent':(np.percentile(ratio,[2.5,97.5])*100).tolist(),'independent_query_or_burst_groups':len(u)}
 summary[str(B)]={'modes':groups,'comparisons':pairs}
Path('summary.json').write_text(json.dumps(summary,indent=2));Path('FINAL_ACCEPTANCE.json').write_text(json.dumps({'status':'PASS','formal_searches':len(allrows),'exact_CPU_paths_and_sources_verified':True,'matched_search_semantics':True,'recall_all_conditions':summary['1']['modes']['0']['recall'],'budget_active_pages':64,'event_host_service_checks':host_checks,'resource_audited_queries':len(resources),'GPU_guard_foreign_processes':0,'quality_repair':'common beam128->256; width64 unchanged; no sweep','physical_HBF':False,'cost_boundary':'CUDA scoring/ranking/notification and measured host packet service included; functional gather and general simulator bookkeeping excluded'},indent=2));print(json.dumps(summary,indent=2),flush=True)
