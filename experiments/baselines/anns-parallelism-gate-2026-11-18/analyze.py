import json,hashlib,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
native=json.loads((OUT/'native_rows.json').read_text());ext=json.loads((OUT/'extended_width.json').read_text());native+=ext['rows']
widths=sorted({r['beam'] for r in native});table=[]
for w in widths:
 rr=[r for r in native if r['beam']==w];ref=rr[0]
 assert all(r['ids']==ref['ids'] for r in rr),'query result depends on concurrency'
 assert all(r['stats']['requests']==ref['stats']['requests'] for r in rr)
 assert all(r['stats']['outstanding_end']==0 for r in rr)
 for c in [1,2,4,8,16]:
  a=[r for r in rr if r['concurrency']==c];assert len(a)==3
  table.append(dict(beam=w,concurrency=c,L=ref['L'],recall=ref['recall'],qps=float(np.mean([r['qps'] for r in a])),qps_min=min(r['qps'] for r in a),qps_max=max(r['qps'] for r in a),requests_per_query=ref['stats']['requests']/800,bytes_per_query=ref['stats']['bytes']/800,observed_peak_outstanding=max(r['stats']['observed_peak_outstanding'] for r in a)))
detail=json.loads((OUT/'detail_batch.json').read_text());dt=[]
for r in detail:
 if not r['detail']:continue
 ev=np.fromfile(OUT/r['file'],'u8').reshape(-1,8);assert len(ev)==2*r['stats'][0]
 # Balance per context/address; cb object addresses are intentionally not persisted.
 sub=ev[ev[:,0]==1];done=ev[ev[:,0]==2];assert len(sub)==len(done)
 assert sorted(map(tuple,sub[:,[3,4,5]].tolist()))==sorted(map(tuple,done[:,[3,4,5]].tolist()))
 times=np.r_[sub[:,2],done[:,2],np.uint64(r['start_ns']),np.uint64(r['end_ns'])];change=np.r_[np.ones(len(sub)), -np.ones(len(done)),0,0];ix=np.argsort(times,kind='stable');times=times[ix];level=np.cumsum(change[ix]);assert level.min()>=0 and level[-1]==0
 delta=np.diff(times.astype('i8'));duration=r['end_ns']-r['start_ns'];dt.append(dict(beam=r['beam'],concurrency=r['concurrency'],repeat=r['repeat'],mean_observed_outstanding=float(np.sum(delta*level[:-1])/duration),fraction_zero_observed=float(np.sum(delta[level[:-1]==0])/duration),peak_observed=int(level.max())))
over=json.loads((OUT/'overhead.json').read_text());oc=[]
for w,c in [(1,1),(4,8),(16,16)]:
 a=[np.mean([r['seconds'] for r in over if r['beam']==w and r['concurrency']==c and r['instrumentation']==i]) for i in [0,1]];oc.append(dict(beam=w,concurrency=c,counter_overhead_percent=100*(a[1]/a[0]-1)))
doc=[]
for w in [1,4,16]:
 for c in [1,16]:
  a=[np.mean([(r['end_ns']-r['start_ns']) for r in detail if r['beam']==w and r['concurrency']==c and r['detail']==i]) for i in [0,1]];doc.append(dict(beam=w,concurrency=c,detailed_trace_overhead_percent=100*(a[1]/a[0]-1)))
sv=json.loads((OUT/'service.json').read_text());st=[]
for ri in [0,1,2]:
 for w in [1,4,16]:
  a=[r for r in sv['runs'] if r['beam']==w and r['rate_index']==ri];assert len(a)==2
  for r in a:
   assert len(r['rows'])==512
   for x in r['rows']:assert x['arrival']<=x['start']<=x['end'];assert abs(x['response_ms']-x['service_ms']-x['wait_ms'])<1e-5
  st.append(dict(beam=w,arrival_rate=a[0]['arrival_rate'],achieved_qps=float(np.mean([r['achieved_qps'] for r in a])),recall=float(np.mean([r['recall'] for r in a])),p99_ms=float(np.mean([r['response_ms']['p99'] for r in a])),p95_ms=float(np.mean([r['response_ms']['p95'] for r in a])),mean_wait_ms=float(np.mean([r['wait_ms']['mean'] for r in a]))))
model=json.loads((OUT/'model.json').read_text());assert len(model['rows'])==896
assert all(0<=r['link_busy_fraction']<=1.00001 for r in model['rows'])
summary=dict(native=table,observed_aio=dt,counter_overhead=oc,detailed_trace_overhead=doc,service=st,validation=dict(native_runs=len(native),native_query_executions=len(native)*800,outputs_invariant_across_concurrency=True,request_counts_invariant_across_concurrency=True,service_runs=len(sv['runs']),service_query_executions=len(sv['runs'])*512,serial_search_paths=len(model['structure']),model_cells=len(model['rows'])),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.suffix in ['.cpp','.py','.so']})
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary['validation']),flush=True)
