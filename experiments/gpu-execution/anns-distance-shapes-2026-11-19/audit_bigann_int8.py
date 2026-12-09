"""CPU-only independent audit; never imports or invokes CuPy."""
import argparse,json,hashlib,shutil,datetime,ast
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();P=Path(a.root)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pos(x):assert len(x) and np.all(np.isfinite(x)) and min(x)>0
ref=np.load(P/'bigann-data/reference_keys.npy');assert ref.shape==(1024,10) and ref.dtype==np.uint64
report=dict(pass_status=True,cpu_only=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),reference_sha256=sha(P/'bigann-data/reference_keys.npy'),suites=[],limitations=[])
for name in ('int8-main-v1','int8-tracegraph-v1'):
 D=P/name;j=json.loads((D/'results.json').read_text());assert j['complete'] and j['status']=='pass' and j['successful_shapes']==8 and len(j['rows'])==32 and len(j['answers'])==8
 assert (j['math_mode'],j['compute_type'],j['input_type'],j['output_type'])==(0,72,3,10)
 r=dict(name=name,results_sha256=sha(D/'results.json'),sources=[],rows=[],archived_answers_repeat=0,remaining_repeats_evidence='Completed hash-bound source executes np.array_equal against old REF for all batches/repetitions; output arrays archived only for repeat0.',fixed_graphs=[],full_cohort_cache_control='No extra32MiB touch between stage and timed graph' if 'tracegraph' in name else 'Host wall; no explicit cache eviction')
 for f,expected in j['sources'].items():
  src=P/f;assert sha(src)==expected;dst=D/'source'/f;dst.parent.mkdir(exist_ok=True)
  if dst.exists():assert sha(dst)==expected
  else:shutil.copy2(src,dst)
  r['sources'].append(dict(file=str(dst),sha256=expected,bound_to_result=True))
 if 'tracegraph' in name:
  f='bigann_int8_tracegraph.py';expected=j['independent_tracegraph_wrapper_sha256'];assert sha(P/f)==expected;dst=D/'source'/f
  if dst.exists():assert sha(dst)==expected
  else:shutil.copy2(P/f,dst)
  ast.parse((P/f).read_text());r['sources'].append(dict(file=str(dst),sha256=expected,bound_to_result=True))
 for B in (1,8,32,128):
  for N in (1,4):
   support=[z for z in j['support'] if z['batch']==B and z['columns']==N];assert len(support)==1 and support[0]['correct'] and support[0]['status']==0 and support[0]['all_candidate_checks']==[0,128,129]
   warm=[z for z in j['warmup'] if z['batch']==B and z['columns']==N];assert len(warm)==1 and warm[0]['first_query']==0 and warm[0]['count']==128 and len(warm[0]['wall_ms'])==128//B;pos(warm[0]['wall_ms'])
   g=[z for z in j['rows'] if z['batch']==B and z['columns']==N and z['scope']=='resident_fixed_batch_graph'];assert len(g)==1;g=g[0]
   assert g['useful_pairs']==B*20000 and g['api_pairs']==B*20000*N and g['api_pair_padding']==N and g['eligible_score_columns']==1 and g['score_bytes']==B*N*20000*4 and g['signed_candidate_payload_bytes']==B*20000*128 and g['padded_query_bytes']==B*N*128 and g['explicit_device_array_bytes']==sum(g['scratch_arrays_bytes'].values()) and g['pinned_payload_bytes']==B*(20000*132+128)
   for k in ('graph_gpu_span_ms','graph_after_32MiB_touch_ms','distance_graph_span_ms'):assert len(g[k])==5;pos(g[k])
   r['fixed_graphs'].append(dict(batch=B,columns=N,query_range=[128,128+B],replays=5,api_padding=N,full_graph_mean_ms=float(np.mean(g['graph_gpu_span_ms'])),touched_full_graph_mean_ms=float(np.mean(g['graph_after_32MiB_touch_ms'])),gemm_only_mean_ms=float(np.mean(g['distance_graph_span_ms']))))
   scope='resident_trace_gpu_graph_span' if 'tracegraph' in name else 'host_u8_payload_to_returned_exact_top10_keys';field='batch_gpu_span_ms' if 'tracegraph' in name else 'batch_wall_ms'
   ss=sorted([z for z in j['rows'] if z['batch']==B and z['columns']==N and z['scope']==scope],key=lambda z:z['repeat']);assert [z['repeat'] for z in ss]==[0,1,2];tt=[]
   for z in ss:
    assert z['confirmation_query_start']==128 and z['confirmation_query_count']==896 and z['exact_top10_agreement'] and len(z[field])==896//B;pos(z[field]);tt+=z[field]
   f=f'answers_b{B}_n{N}.npy';ar=np.load(D/f);assert ar.dtype==np.uint64 and ar.shape==(896,10) and np.array_equal(ar,ref[128:]);ledger=next(z for z in j['answers'] if z['file']==f);assert sha(D/f)==ledger['sha256']
   r['rows'].append(dict(batch=B,columns=N,api_pair_multiplier=N,archived_answer_file=f,archived_answer_sha256=sha(D/f),archived_answer_repeat=0,archived_query_count=896,archived_exact_equal=True,runtime_asserted_repeats=[0,1,2],runtime_asserted_query_instances=2688,timing_scope=scope,timing_samples=len(tt),mean_batch_ms=float(np.mean(tt)),mean_per_query_us=float(np.mean(tt)*1000/B),per_repeat_mean_batch_ms=[float(np.mean(z[field])) for z in ss]))
 report['suites'].append(r)
# Independent integer algebra sanity: exhaustive one-dimensional uint8 pairs.
v=np.arange(256,dtype=np.int64);s=v-128;assert np.array_equal((v[:,None]-v[None,:])**2,s[:,None]**2+s[None,:]**2-2*s[:,None]*s[None,:])
report['precision_cpu_proof']=dict(exhaustive_scalar_pairs=65536,signed_range=[-128,127],max_norm=2097152,max_abs_dot=2097152,conservative_intermediate_abs_bound=8388608,max_l2=8323200,int32_safe=True,description='Lossless signed shift preserves exact differences. CUDA conversion accumulates signed squared norms and computes INT32 GEMM dot; column0 only reconstructs key. Dummy columns are zero in shifted space, cannot enter top10. No quantization/TF32.')
report['limitations']=[
'Each suite independently archives8 rep0 arrays=7168 query outputs. Reps1/2 have completed source assertions and metadata, not archived output arrays. Across both suites16 arrays=14336 independently checked outputs; runtime assertions cover43008 query instances.',
'Full896 tracegraph has no extra32MiB touch. Root resident confirmation touches32MiB before each replay. They share query cohort and semantics but not cache perturbation; do not describe as strictly paired or cold-cache comparison. Fixed-first-batch INT8 rows separately include touched and untouched5-replay values.',
'Main ordinary wall starts before host pinned copies/H2D and stops after blocking cp.asnumpy returns; it includes conversion, GEMM, keys/top10 and GPU wait, excludes allocation/setup/reference validation. No timing CUDAevents in ordinary path.',
'Tracegraph external CUDAevent nodes are inside captured conversion+GEMM+keys+top10 graph. Each real batch is staged and synchronized before graph; D2H and validation occur after service_end. GPU graph scheduling span is not CUPTI kernel-active sum or host wall, and includes no storage/candidate generation/arrival batching.',
'Graph wrapper dynamically replaces exact strings in hash-bound base and records wrapper hash; preserved base+wrapper reproducibly specify executed source. No direct expanded-source hash was saved in original result.',
'N1 has1x API pairs; N4 has4x API pairs and4x score columns but only column0 is eligible. Candidate signed bytes stay1x. This is API-level arithmetic geometry, not hardware Tensor Core utilization or internal kernel tile occupancy.',
'cuBLAS success and integer semantics do not establish Tensor Core execution. Activity/profile evidence is reviewed separately; this audit does not upgrade execution-unit claims.',
'Fixed realR20000,D128 candidate consumption only; these results do not cover ANN candidate generation, SSD/HBF supply, group arrival delays or overall endpoint throughput.'
]
(P/'AUDIT_BIGANN_INT8.json').write_text(json.dumps(report,indent=2));lines=['# Independent BIGANN INT8 CPU audit','','PASS: both completed suites,8 shapes each, all896 queries×3 repetitions recorded. All16 archived rep0 arrays exactly match original reference, with file hashes verified. All base/kernel/helper/wrapper SHA values match saved source snapshots.','','| Suite | B | N | Mean batch ms | Mean per-query us |','|---|---:|---:|---:|---:|']
for suite in report['suites']:
 for z in suite['rows']:lines.append(f'| {suite["name"]} | {z["batch"]} | {z["columns"]} | {z["mean_batch_ms"]:.6f} | {z["mean_per_query_us"]:.6f} |')
lines+=['','## Precision and API shape','','uint8→int8 uses the exact shift x−128, q−128; INT32 norms/dot reconstruct the same integer L2. Exhaustive65536 scalar pairs pass independent CPU algebra check; D128 maximum distance8,323,200 and conservative intermediate bound8,388,608 fit INT32. N4 dummy columns are zero in signed space and excluded before key/top10. N1/N4 API pair multipliers1/4 are verified.','','## Evidence boundaries','']+['- '+z for z in report['limitations']]+[''];(P/'AUDIT_BIGANN_INT8.md').write_text('\n'.join(lines));print(json.dumps(dict(passed=True,archived_arrays=16,runtime_query_instances=43008,source_snapshots=9)))
