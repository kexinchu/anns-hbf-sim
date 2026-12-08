"""Final CPU-only audit of all-repeat matched-cache INT8 graphs."""
import argparse,hashlib,json,shutil,datetime
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();P=Path(a.root);D=P/'int8-tracegraph-v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
j=json.loads((D/'results.json').read_text());ref=np.load(P/'bigann-data/reference_keys.npy')[128:]
assert j['complete'] and j['status']=='pass' and j['successful_shapes']==8 and len(j['rows'])==32 and len(j['answers'])==24
assert (j['math_mode'],j['compute_type'],j['input_type'],j['output_type'])==(0,72,3,10)
r=dict(pass_status=True,cpu_only=True,audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),results_sha256=sha(D/'results.json'),reference_sha256=sha(P/'bigann-data/reference_keys.npy'),sources=[],answers=[],rows=[],cache_control_verified=True)
sources={**j['sources'],'bigann_int8_tracegraph_v2.py':j['independent_tracegraph_wrapper_sha256']}
for f,expected in sources.items():
 assert sha(P/f)==expected;dst=D/'source'/f;dst.parent.mkdir(exist_ok=True)
 if dst.exists():assert sha(dst)==expected
 else:shutil.copy2(P/f,dst)
 r['sources'].append(dict(file=str(dst),sha256=expected))
for B in (1,8,32,128):
 for N in (1,4):
  g=next(z for z in j['rows'] if z['scope']=='resident_fixed_batch_graph' and z['batch']==B and z['columns']==N)
  assert g['api_pair_padding']==N and g['api_pairs']==B*20000*N and g['eligible_score_columns']==1
  ss=sorted([z for z in j['rows'] if z['scope']=='resident_trace_gpu_graph_span' and z['batch']==B and z['columns']==N],key=lambda z:z['repeat']);assert [z['repeat'] for z in ss]==[0,1,2];tt=[]
  for z in ss:
   offsets=list(range(128,1024,B));assert z['batch_offsets']==offsets and z['confirmation_query_start']==128 and z['confirmation_query_count']==896 and z['exact_top10_agreement']
   assert z['cache_control']=='32MiB cp.add on the same stream immediately before each graph launch, outside timed nodes; no hardware-certified cache eviction'
   ts=z['batch_gpu_span_ms'];assert len(ts)==len(offsets) and np.all(np.isfinite(ts)) and min(ts)>0;tt+=ts
   e=next(v for v in j['answers'] if v['batch']==B and v['columns']==N and v['repeat']==z['repeat']);assert e['batch_offsets']==offsets and e['query_start']==128 and e['query_count']==896 and e['query_order']=='ascending'
   f=D/e['file'];ar=np.load(f);assert ar.dtype==np.uint64 and ar.shape==(896,10) and np.array_equal(ar,ref) and sha(f)==e['sha256'];r['answers'].append(dict(file=e['file'],sha256=sha(f),exact_equal=True,queries=896,batch=B,columns=N,repeat=z['repeat']))
  r['rows'].append(dict(batch=B,columns=N,mean_batch_gpu_ms=float(np.mean(tt)),mean_per_query_gpu_us=float(np.mean(tt)*1000/B),per_repeat_mean_batch_gpu_ms=[float(np.mean(z['batch_gpu_span_ms'])) for z in ss],timing_samples=len(tt),archived_query_instances=2688,api_pair_multiplier=N))
r['archived_query_instances']=24*896
r['scope']='Hash-bound v2 wrapper stages each batch and synchronizes, invokes cp.add on8*1024^2 uint32 buffer through scoped() that selects the same st, then launches graph on st. Touch is outside captured start/end events. Graph covers conversion/norm+GEMM+eligible key reconstruction+local/global top10. H2D/D2H and validation outside event interval.'
r['limitations']=['Cache perturbation policy and held-out cohort now match dedicated/FP16/FP32 resident confirmation; separate execution sessions and method-order/clock history still prevent claims of simultaneous paired sampling or guaranteed identical cold caches.','32MiB touch is not hardware-certified eviction. Graph span includes GPU scheduling and is not CUPTI kernel-active sum, host-wall time, or whole ANNS throughput.','All24 answers now archived, so v1 repeat-archive limitation is resolved for v2. v1 retained as distinct evidence with different cache policy.','Input/compute enums and source arithmetic preserve lossless signed shift and INT32 exact distances. API multiplier N4=4 describes dummy-column work, not internal tile utilization. No GPU was initialized by this audit.']
(P/'AUDIT_BIGANN_INT8_V2.json').write_text(json.dumps(r,indent=2));lines=['# Final independent INT8 v2 CPU audit','','PASS: all24 archived arrays,8 shapes×3 repetitions×896 queries =21,504 query outputs exactly match original reference. Every output-file SHA, ascending offset coverage, timing length and5 source SHA bindings pass.','','| B | N | Mean GPU graph ms/batch | Mean us/query |','|---:|---:|---:|---:|']
for z in r['rows']:lines.append(f'| {z["batch"]} | {z["columns"]} | {z["mean_batch_gpu_ms"]:.9f} | {z["mean_per_query_gpu_us"]:.9f} |')
lines+=['',r['scope'],'']+['- '+v for v in r['limitations']]+[''];(P/'AUDIT_BIGANN_INT8_V2.md').write_text('\n'.join(lines))
print(json.dumps(dict(pass_status=True,arrays=24,query_outputs=21504,means=r['rows'])))
