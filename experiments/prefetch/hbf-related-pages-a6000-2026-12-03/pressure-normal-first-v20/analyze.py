from pathlib import Path
import json,numpy as np,collections
P=Path(__file__).resolve().parent;rows=[];resources=[];bursts=[];press=[];resource_batches=[]
for B in (1,8):
 for rep in (0,1):
  for rule in (0,1):
   name=f'full-b{B}-r{rep}-p{rule}'
   for l in (P/(name+'.jsonl')).open():
    z=json.loads(l);assert z['pressure_normal_first']==rule;rows.append(dict(z,rep=rep,rule=rule))
   for l in (P/(name+'-bursts.jsonl')).open():bursts.append(dict(json.loads(l),rep=rep,rule=rule))
   r=json.loads((P/f'resources-b{B}-r{rep}-p{rule}.json').read_text());resources.extend(r['queries']);press.extend(r['pressure']);resource_batches.extend(r['batches'])
assert len(rows)==len(resources)==768
lookup={(z['B'],z['rep'],z['query'],z['mode'],z['rule']):z for z in rows}
for z in resources:
 r=lookup[z['B'],z['rep'],z['query'],z['mode'],z['rule']];assert z['finish_ps']==r['latency_ps'];r['resources']=z
comparisons=0
for B in (1,8):
 for rep in (0,1):
  for q in range(144,176):
   base=lookup[B,rep,q,0,0]
   for mode,rule in [(0,1),(8,0),(8,1),(10,0),(10,1)]:
    r=lookup[B,rep,q,mode,rule]
    for k in ('ids','wave_hashes','demand_pages','rounds','mandatory_scored','recall'):assert r[k]==base[k],(B,rep,q,mode,rule,k)
    comparisons+=1
summary=[]
for B in (1,8):
 for mode in (0,8,10):
  for rule in (0,1):
   rs=[r for r in rows if (r['B'],r['mode'],r['rule'])==(B,mode,rule)];assert len(rs)==64
   bb=[r for r in bursts if (r['B'],r['mode'],r['rule'])==(B,mode,rule)]
   d=dict(B=B,mode=mode,rule=rule,n=len(rs),mean_ms=float(np.mean([r['latency_ps']/1e9 for r in rs])),p95_ms=float(np.percentile([r['latency_ps']/1e9 for r in rs],95)),repeat_ms=[float(np.mean([r['latency_ps']/1e9 for r in rs if r['rep']==rep])) for rep in (0,1)])
   for k in ('recall','pages','rounds','score_ps','signal_cost_ps','ready_hits','inflight_hits','discarded'):d[k]=float(np.mean([r[k] for r in rs]))
   for k in ('score_jobs','extra_score_jobs','short_jobs','short_pages','pressure_jobs','fallback_jobs','deferrals','defer_wait_ps','frame_blocked_ps'):d[k]=float(np.mean([r['resources'][k] for r in rs]))
   d['parts_us']={k:float(np.mean([r['resources']['parts_ps'].get(k,0)/1e6 for r in rs])) for k in ('own_score','own_merge','own_control','exposed_data_wait','covered_data_wait','runnable_gpu_wait','scheduler_gap')}
   for k in ('GPU_busy_ps','HBF_outstanding_ps','overlap_ps','gpu_jobs','gpu_batches','control_batches','max_gpu_batch_queries','pressure_flushes'):d['burst_'+k]=float(np.mean([r[k] for r in bb]))
   rb=[x for x in resource_batches if (x['B'],x['mode'],x['rule'])==(B,mode,rule)]
   for kind in ('score','merge'):d['burst_'+kind+'_batches']=float(np.mean([x['counts'].get(kind,0) for x in rb]))
   assert abs(d['burst_score_batches']+d['burst_merge_batches']-d['burst_gpu_batches'])<1e-8
   summary.append(d)
contrasts=[]
for B in (1,8):
 for label,a,b in [('rule_none',(0,1),(0,0)),('rule_global',(8,1),(8,0)),('rule_fair',(10,1),(10,0)),('new_global_vs_new_none',(8,1),(0,1)),('new_fair_vs_new_none',(10,1),(0,1)),('old_global_vs_old_none',(8,0),(0,0)),('old_fair_vs_old_none',(10,0),(0,0))]:
  vals=np.array([np.mean([(lookup[(B,r,q)+a]['latency_ps']-lookup[(B,r,q)+b]['latency_ps'])/1e9 for r in (0,1)]) for q in range(144,176)]).reshape(32//B,B).mean(axis=1)
  boot=np.random.default_rng(20261207).choice(vals,(10000,len(vals)),replace=True).mean(axis=1)
  contrasts.append(dict(B=B,label=label,delta_ms=float(vals.mean()),group_deltas_ms=vals.tolist(),arrival_groups=len(vals),CI95_ms=np.percentile(boot,[2.5,97.5]).tolist(),repeat_delta_ms=[float(np.mean([(lookup[(B,r,q)+a]['latency_ps']-lookup[(B,r,q)+b]['latency_ps'])/1e9 for q in range(144,176)])) for r in (0,1)]))
(P/'summary.json').write_text(json.dumps(dict(summary=summary,contrasts=contrasts,exact_path_comparisons=comparisons,full_searches=len(rows),resource_paths=len(resources),pressure_snapshots=len(press)),indent=2))
print('ANALYSIS PASSED',comparisons)
