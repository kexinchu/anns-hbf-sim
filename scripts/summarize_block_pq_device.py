import json,pathlib,numpy as np,sys
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'latency.json').read_text())['records'];summary={}
for backend in ['old','device']:
 for k in [0,1]:
  rows=[v for v in r if v['backend']==backend and v['k']==k];lat=np.array([v['e2e_seconds']*1000 for v in rows])
  summary[f'{backend}-k{k}']=dict(count=len(rows),mean_ms=float(lat.mean()),median_ms=float(np.median(lat)),p95_ms=float(np.percentile(lat,95)),recall=float(np.mean([v['recall'] for v in rows])),rounds=float(np.mean([v['rounds'] for v in rows])),batches=float(np.mean([v['dependency_batches'] for v in rows])),pages=float(np.mean([v['hbf_pages'] for v in rows])))
ids=sorted(set(v['query'] for v in r));assert len(ids)==96 and len(r)==1152
for backend in ['old','device']:
 a0,a1=summary[backend+'-k0'],summary[backend+'-k1']
 assert min(a0['recall'],a1['recall'])>=.99 and abs(a0['recall']-a1['recall'])<=.005
 assert a0['count']==288 and a1['count']==288
rng=np.random.default_rng(481)
for backend in ['old','device']:
 arrays=[np.array([np.mean([v['e2e_seconds'] for v in r if v['backend']==backend and v['k']==k and v['query']==q]) for q in ids]) for k in [0,1]]
 a,b=arrays;pick=rng.integers(0,len(ids),(10000,len(ids)));ratio=b[pick].mean(1)/a[pick].mean(1)
 summary[backend+'-paired-k1-over-k0']=dict(ratio=float(b.mean()/a.mean()),ci95=np.quantile(ratio,[.025,.975]).tolist())
profiles=json.loads((p/'profile.json').read_text());summary['profile']={}
for k in [0,1]:
 rows=[v for v in profiles if v['k']==k]
 summary['profile'][str(k)]={'old_call_wall_ms':{key:float(np.mean([v['old_exclusive_call_wall'][key] for v in rows])*1000) for key in rows[0]['old_exclusive_call_wall']},'device_stage_ms':{key:float(np.mean([v['device']['stages'][key] for v in rows])*1000) for key in rows[0]['device']['stages']}}
(p/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
