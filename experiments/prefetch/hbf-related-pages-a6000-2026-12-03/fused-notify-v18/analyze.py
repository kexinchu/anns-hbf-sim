from pathlib import Path
import json,collections,numpy as np
p=Path(__file__).resolve().parent;rows=[];bursts=[];modes=(0,6,8,9,10)
for B in (1,8):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}'
  for l in (p/(name+'.jsonl')).open():r=json.loads(l);r['rep']=rep;rows.append(r)
  for l in (p/(name+'-bursts.jsonl')).open():r=json.loads(l);r['rep']=rep;bursts.append(r)
assert len(rows)==640
summary={};contrasts={}
for B in (1,8):
 for m in modes:
  a=[r for r in rows if r['B']==B and r['mode']==m];assert len(a)==64
  fields=['latency_ps','pages','rounds','recall','score_ps','merge_ps','control_ps','signals','notifications','signal_cost_ps','pref_reads','promoted','ready_hits','inflight_hits','fair_grants','discarded','rejected']
  d={k:float(np.mean([r[k] for r in a])) for k in fields};d['p95_ms']=float(np.percentile([r['latency_ps']/1e9 for r in a],95));d['repeat_ms']=[float(np.mean([r['latency_ps']/1e9 for r in a if r['rep']==rep])) for rep in (0,1)]
  d['queued_promotions']=d['promoted']-d['ready_hits']-d['inflight_hits'];d['phys_spec_reads']=d['pref_reads']-d['queued_promotions'];d['suppressed_notifications']=d['signals']-d['notifications']
  bb=[r for r in bursts if r['B']==B and r['mode']==m]
  for k in ['GPU_busy_ps','HBF_outstanding_ps','overlap_ps','control_batches','gpu_batches','gpu_jobs','peak_frames','pressure_flushes']:d['burst_'+k]=float(np.mean([r[k] for r in bb]))
  summary[f'B{B}_m{m}']=d
 lookup={(r['mode'],r['query'],r['rep']):r for r in rows if r['B']==B}
 for label,weights in [('old_vs_none',{6:1,0:-1}),('fused_vs_none',{8:1,0:-1}),('fair_vs_none',{9:1,0:-1}),('both_vs_none',{10:1,0:-1}),('signal_only',{8:1,6:-1}),('admission_only',{9:1,6:-1}),('admission_after_fusion',{10:1,8:-1}),('fusion_after_admission',{10:1,9:-1}),('interaction',{10:1,8:-1,9:-1,6:1})]:
  v=np.array([np.mean([sum(w*lookup[m,q,rep]['latency_ps']/1e9 for m,w in weights.items()) for rep in (0,1)]) for q in range(144,176)]);rng=np.random.default_rng(20261206);boot=rng.choice(v,(10000,len(v)),replace=True).mean(axis=1)
  grouped=v.reshape(32//B,B).mean(axis=1);groupboot=rng.choice(grouped,(10000,len(grouped)),replace=True).mean(axis=1)
  contrasts[f'B{B}_{label}']={'arrival_group_CI95_ms':np.percentile(groupboot,[2.5,97.5]).tolist(),'arrival_groups':len(grouped),'delta_ms':float(v.mean()),'query_cluster_CI95_ms':np.percentile(boot,[2.5,97.5]).tolist(),'negative_query_fraction':float(np.mean(v<0))}
 for q in range(144,176):
  for rep in (0,1):
   base=lookup[0,q,rep]
   for m in (6,8,9,10):
    r=lookup[m,q,rep]
    for k in ('ids','wave_hashes','demand_pages','rounds','mandatory_scored','recall'):assert r[k]==base[k]
    assert r['spec_scored']==r['spec_committed']==0 and r['pages']==r['mandatory_scored']+r['discarded']
fragmentation=[]
for B in (1,8):
 for rep in (0,1):
  rem={};totals=collections.defaultdict(lambda:collections.Counter())
  for line in (p/f'full-b{B}-r{rep}-waves.jsonl').open():
   z=json.loads(line);key=z['query'],z['mode']
   if z['event']=='control':
    rem[key]=z['nd'];totals[z['mode']]['minimum_score_jobs']+=(z['nd']+1023)//1024
   elif z['event']=='score_batch':
    n=len(z['pages']);assert 0<n<=rem[key]
    totals[z['mode']]['actual_score_jobs']+=1
    if n<1024 and n<rem[key]:totals[z['mode']]['early_short_jobs']+=1;totals[z['mode']]['early_short_pages']+=n
    rem[key]-=n
  for m,t in totals.items():
   actual=sum(r['gpu_jobs'] for r in bursts if r['B']==B and r['rep']==rep and r['mode']==m)-sum(r['rounds'] for r in rows if r['B']==B and r['rep']==rep and r['mode']==m)
   if m:assert actual==t['actual_score_jobs']
   else:t['actual_score_jobs']=actual
   assert actual>=t['minimum_score_jobs'];fragmentation.append({'B':B,'rep':rep,'mode':m,**t})
(p/'summary.json').write_text(json.dumps({'fragmentation':fragmentation,'summary':summary,'contrasts':contrasts,'scope':'640 full searches;32 historical queries;2 repeats;paired query-cluster bootstrap excludes long-term drift; negative delta means faster'},indent=2))
print(json.dumps(summary,indent=2))
