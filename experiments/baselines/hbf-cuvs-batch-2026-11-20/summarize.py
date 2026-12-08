from pathlib import Path
import json,csv,statistics as st
import numpy as np
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20')
out={}
for engine in ['grouped','native']:
 f=P/(engine+'_results.json')
 if not f.exists():continue
 rows=json.loads(f.read_text());result=[]
 for B in [64,128,256,512,1024,2048,4096]:
  rr=[r for r in rows if r['batch']==B]
  if not rr:continue
  a=dict(batch=B,samples=len(rr),sweeps=len(set(r['rep'] for r in rr)),wall_ms=st.mean(r['wall_ms'] for r in rr),median_ms=st.median(r['wall_ms'] for r in rr),p95_ms=float(np.percentile([r['wall_ms'] for r in rr],95)),per_query_us=st.mean(r['wall_ms'] for r in rr)*1000/B,qps=B*1000/st.mean(r['wall_ms'] for r in rr),recall=st.mean(r['recall'] for r in rr),set_agreement=min(r['set_agreement'] for r in rr if r['set_agreement'] is not None),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']})
  a['endpoint_minus_event_sum_ms']=a['wall_ms']-sum(a['stages_ms'].values())
  a['sweep_wall_ms']=[st.mean(r['wall_ms'] for r in rr if r['rep']==rep) for rep in sorted(set(r['rep'] for r in rr))]
  if engine=='grouped':
   a.update(useful_flops=st.mean(r['useful_flops'] for r in rr),tile_flops=st.mean(r['tile_fma_flops'] for r in rr),live_bytes=max(r['gpu_live_bytes'] for r in rr),reserved_bytes=max(r['reserved_bytes'] for r in rr))
   a['useful_fraction']=a['useful_flops']/a['tile_flops'];a['gemm_useful_tflops']=a['useful_flops']/a['stages_ms']['gemm']/1e9;a['gemm_issued_tflops']=a['tile_flops']/a['stages_ms']['gemm']/1e9
   a['gemm_endpoint_pct']=100*a['stages_ms']['gemm']/a['wall_ms'];a['selection_endpoint_pct']=100*(a['stages_ms']['local_top10']+a['stages_ms']['global_merge'])/a['wall_ms']
  else:a.update(rmm_peak_bytes=max(r['rmm_peak_bytes'] for r in rr),cupy_reserved_bytes=max(r['cupy_reserved_bytes'] for r in rr))
  result.append(a)
 out[engine]=result
 with (P/(engine+'_summary.csv')).open('w') as f:
  flat=[{**{k:v for k,v in r.items() if not isinstance(v,(dict,list))},**r['stages_ms']} for r in result]
  w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
(P/'summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
