import json,numpy as np,hashlib,cupy as cp
from pathlib import Path
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs');z=np.load('test2048.npz');q=z['queries'];keys={x.tobytes() for x in q};assert len(keys)==2048
out={}
for f in ['train_queries.npz','validation_queries.npz','test_queries.npz']:
 a=np.load(r/f)['queries'];out[f]=sum(x.tobytes() in keys for x in a)
assert not any(out.values()),out
res=json.load(open('results.json'));summary=[];device_total=cp.cuda.runtime.memGetInfo()[1]
for B in [128,1024,2048]:
 for refresh in [False,True]:
  methods=sorted({x['method'] for x in res['rows'] if x['batch']==B and x['refresh']==refresh})
  for method in methods:
   rr=[x for x in res['rows'] if x['batch']==B and x['refresh']==refresh and x['method']==method]
   if not rr:continue
   row=dict(batch=B,refresh=refresh,method=method,samples=len(rr),mean_ms=float(np.mean([x['wall_ms'] for x in rr])),min_ms=min(x['wall_ms'] for x in rr),max_ms=max(x['wall_ms'] for x in rr),recall=float(np.mean([x['recall'] for x in rr])),good_fraction=float(np.mean([x['good_fraction'] for x in rr])),agreement=min(x['set_agreement'] for x in rr),live_GiB=max(x['live_pool_bytes'] for x in rr)/1024**3,physical_used_GiB=(device_total-min(x['device_free_bytes'] for x in rr))/1024**3,stages_ms={k:float(np.mean([x['stages_ms'][k] for x in rr])) for k in rr[0]['stages_ms']})
   row['effective_TFLOPs']=sum(x['useful_flops'] for x in rr)/sum(x['wall_ms'] for x in rr)/1e9;row['core_TFLOPs']=sum(x['useful_flops'] for x in rr)/sum(x['stages_ms']['gemm_local_top10'] for x in rr)/1e9;row['padding_factor']=sum(x['padded_flops'] for x in rr)/sum(x['useful_flops'] for x in rr);row['qps']=B/row['mean_ms']*1000
   summary.append(row)
for row in summary:
 row['pair_padding_factor']=row['padding_factor']
 if row['method'].startswith('fused'):row['padding_factor']*=208/200
Path('summary.json').write_text(json.dumps(dict(content_overlap=out,unique_test_queries=len(keys),padding_note='Raw padded_flops counts query/vector padding only. Corrected padding_factor includes fused D=200 padded to208. This is static FMA accounting, not measured instruction counts.',summary=summary),indent=2));print(json.dumps(dict(content_overlap=out,summary=summary),indent=2))
