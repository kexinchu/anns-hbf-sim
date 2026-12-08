"""CPU-only independent audit of fixed-candidate BIGANN outputs. No CuPy import."""
import argparse,hashlib,json,shutil,datetime
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();P=Path(a.root)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def objsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def positive(xs):assert len(xs)>0 and np.all(np.isfinite(xs)) and np.all(np.asarray(xs)>0)
ref=np.load(P/'bigann-data/reference_keys.npy');ids=np.load(P/'bigann-data/ids.npy',mmap_mode='r');assert ref.shape==(1024,10) and ref.dtype==np.uint64
assert ids.shape==(1024,20000) and ids.dtype==np.uint32
m=json.loads((P/'bigann-main-v2/results.json').read_text());u=json.loads((P/'bigann-union/results.json').read_text());assert m['complete'] and u['complete'] and not u['error']
report=dict(audited_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_script_sha256=sha(__file__),cpu_only=True,reference_file_sha256=sha(P/'bigann-data/reference_keys.npy'),reference_scope='Exported original run exact top10 keys; rows128:1024, uint64 (integer squared L2 <<32)|original ID.',input_manifest_sha256=sha(P/'bigann-data/manifest.json'),main_results_sha256=sha(P/'bigann-main-v2/results.json'),union_results_sha256=sha(P/'bigann-union/results.json'),source_snapshots=[],main=[],union=[],graphs=[],limitations=[])
assert report['input_manifest_sha256']==u['input_manifest_sha256']
# Preserve matching deployed sources without overwriting any existing snapshot.
for filename,expected in [('bigann_bench.py',m['benchmark_sha256']),('bigann_kernels.cu',m['kernel_sha256']),('grouped_blas.py',u['source_sha256'][str(P/'grouped_blas.py')])]:
 src=P/filename;assert sha(src)==expected,(filename,sha(src),expected)
 dst=P/'bigann-main-v2/source'/filename;dst.parent.mkdir(exist_ok=True)
 if dst.exists():assert sha(dst)==expected
 else:shutil.copy2(src,dst)
 report['source_snapshots'].append(dict(file=str(dst),sha256=sha(dst),result_binding='main result' if filename!='grouped_blas.py' else 'union result and contemporaneous deployed helper; main result does not bind helper hash'))
for name,expected in u['source_sha256'].items():
 filename=Path(name).name
 src=P/'bigann-union/source'/filename
 assert src.exists() and sha(src)==expected,(name,str(src))
# Full held-out host-to-result timing and answer coverage.
for B in (1,8,32,128):
 rr=[r for r in m['rows'] if r['batch']==B and r['scope']=='host_u8_payload_to_returned_exact_top10_keys']
 tune=[r for r in m['tuning'] if r['batch']==B];assert len(tune)==9
 for r in tune:assert len(r['wall_ms'])==128//B;positive(r['wall_ms'])
 best=min(tune,key=lambda r:np.mean(r['wall_ms']))['variant']
 methods={r['variant'] for r in rr};assert methods=={best,'grouped_f32','batched_f32','batched_f16'} and len(rr)==12
 for v in sorted(methods):
  ss=sorted([r for r in rr if r['variant']==v],key=lambda r:r['repeat']);assert [r['repeat'] for r in ss]==[0,1,2]
  timings=[]
  for r in ss:
   assert r['confirmation_query_start']==128 and r['confirmation_query_count']==896 and r['exact_top10_agreement']
   assert len(r['batch_wall_ms'])==896//B and len(r['stage_event_spans_ms'])==896//B and all(x=={} for x in r['stage_event_spans_ms']);positive(r['batch_wall_ms']);timings.extend(r['batch_wall_ms'])
  fn=P/'bigann-main-v2'/f'answers_b{B}_{v}.npy';out=np.load(fn);assert out.shape==(896,10) and out.dtype==np.uint64 and np.array_equal(out,ref[128:])
  report['main'].append(dict(batch=B,variant=v,selected_by_first128_host_wall=v==best,archived_answer_file=fn.name,archived_answer_repeat=0,archived_query_count=896,archived_exact_equal=True,answer_file_sha256=sha(fn),runtime_asserted_repeats=[0,1,2],runtime_asserted_query_instances=2688,ordinary_wall_samples=len(timings),mean_batch_wall_ms=float(np.mean(timings)),mean_per_query_ms=float(np.mean(timings)/B),per_repeat_mean_batch_ms=[float(np.mean(r['batch_wall_ms'])) for r in ss],event_instrumentation=False))
 gg=[r for r in m['rows'] if r['batch']==B and r['scope']=='resident_fixed_batch_graph'];assert len(gg)==12
 for r in gg:
  for key in ('graph_gpu_span_ms','graph_after_32MiB_touch_ms','distance_graph_span_ms','selection_graph_span_ms'):assert len(r[key])==5;positive(r[key])
  report['graphs'].append(dict(suite='main',batch=B,variant=r['variant'],confirmed_data_rows=[128,128+B],replays=5,mean_batch_graph_ms=float(np.mean(r['graph_gpu_span_ms'])),not_full896=True))
assert len(m['rows'])==96
# Union has independently archived all three repetitions.
union_counts={}
for B in (8,32,128):
 for lo in range(128,1024,B):union_counts[B,lo]=len(np.unique(ids[lo:lo+B]))
 for rep in range(3):
  rr=sorted([r for r in u['rows'] if r['batch']==B and r['repeat']==rep],key=lambda r:r['row_begin']);assert [r['row_begin'] for r in rr]==list(range(128,1024,B))
  fn=P/'bigann-union'/f'answers_b{B}_rep{rep}.npy';out=np.load(fn);assert out.shape==(896,10) and out.dtype==np.uint64 and np.array_equal(out,ref[128:])
  for r in rr:
   lo=r['row_begin'];assert r['row_end']==lo+B and r['exact_reference_equal'] and not r['sync_stages'] and not r['cuda_event_instrumentation'] and r['stage_gpu_event_envelope_ms']=={}
   assert r['union_candidates']==union_counts[B,lo] and r['useful_pairs']==B*20000 and r['dense_pairs']==B*r['union_candidates'] and r['score_bytes']==4*r['dense_pairs']
   assert r['output_sha256']==objsha(out[lo-128:lo-128+B])==objsha(ref[lo:lo+B])
   assert abs(sum(r['host_phase_wall_ms'].values())-r['wall_ms'])<1e-5;positive([r['wall_ms']])
  tt=[r['wall_ms'] for r in rr]
  report['union'].append(dict(batch=B,repeat=rep,archived_query_count=896,archived_exact_equal=True,answer_file_sha256=sha(fn),batch_output_hashes_verified=len(rr),cpu_unique_ID_counts_verified=True,mean_batch_wall_ms=float(np.mean(tt)),mean_per_query_ms=float(np.mean(tt)/B),event_instrumentation=False))
for r in u['graphs']:
 B=r['batch'];assert r['row_begin']==128 and r['union_candidates']==union_counts[B,128] and len(r['graph_gpu_span_ms'])==5;positive(r['graph_gpu_span_ms'])
 report['graphs'].append(dict(suite='union',batch=B,confirmed_data_rows=[128,128+B],replays=5,mean_batch_graph_ms=float(np.mean(r['graph_gpu_span_ms'])),not_full896=True))
assert len(u['rows'])==441
report['union_runtime_query_instances']=sum(r['batch'] for r in u['rows']);assert report['union_runtime_query_instances']==8064
summary_path=P/'bigann-main-v2/summary.json'
if summary_path.exists():
 s=json.loads(summary_path.read_text())
 for r in s['host']:
  z=next(x for x in report['main'] if x['batch']==r['batch'] and x['variant']==r['method']);assert abs(r['wall_ms']-z['mean_batch_wall_ms'])<1e-10
 for r in s['resident']:
  z=next(x for x in report['graphs'] if x['suite']=='main' and x['batch']==r['batch'] and x['variant']==r['method']);assert abs(r['graph_us']/1000-z['mean_batch_graph_ms'])<1e-10
 report['main_summary_means_verified']=True
report['limitations']=[
'Main archives only repeat0 answers (16 files,14336 query outputs). Repeats1/2 equality is supported by completed hash-bound script assertions and JSON, not separately saved arrays. Union archives all3 repeats (9 files,8064 query outputs), each independently compared.',
'Both original graph suites replay only first confirmation batch at row128; no full896 resident performance claim. Main later resident-confirmation and INT8 are not included in this checkpoint.',
'Main dedicated winner is selected on host-payload-to-result wall over first128 queries, not on resident GPU service. Main measures all12 variants only on first-batch resident graphs.',
'Graph spans include layout/gather/conversion/norm where relevant, distance and selection; main separate distance/selection spans are separate replay experiments and must not be added as a decomposition of full graph. Union graph excludes GPU unique/dynamic allocation/H2D/D2H. Ordinary wall includes these costs.',
'Union host_phase_wall_ms measures host issue or blocked durations; d2h includes any remaining prior GPU work wait. These fields are not isolated GPU kernel or transfer service times.',
'32MiB touch is cache perturbation, not certified eviction. Repeated fixed-input graphs can benefit from cache and graph replay.',
'Main result binds benchmark and kernel hash but not grouped_blas helper hash. Preserved contemporaneous helper matches union result; main historical helper identity is not independently cryptographically certified by main result.',
'Both experiments fix original candidate lists and top10 semantics, R=20000,D=128 public BIGANN. Neither includes ANN candidate generation, NVMe I/O, producer dependencies, arrival batching/queueing, or HBF hardware. Host wall is candidate-stage service, not whole ANNS endpoint throughput.'
]
report['pass']=True
(P/'AUDIT_BIGANN.json').write_text(json.dumps(report,indent=2))
lines=['# Independent BIGANN CPU audit','',f'Audit passed at {report["audited_at_utc"]}. No GPU context or load was started.','', 'All 16 main repeat0 arrays and all 9 union arrays exactly match original CPU reference rows128:1024, including tie-breaking. All union per-batch output hashes and true original-ID union sizes match CPU reconstruction. Main/union runtime completion and expected repetition/range coverage pass. Main summary means match raw timing samples.','', '| Batch | Method | Mean batch wall ms | Mean per query ms |','|---:|---|---:|---:|']
for r in report['main']:lines.append(f'| {r["batch"]} | {r["variant"]} | {r["mean_batch_wall_ms"]:.6f} | {r["mean_per_query_ms"]:.6f} |')
for B in (8,32,128):
 rr=[r for r in report['union'] if r['batch']==B];ms=float(np.mean([r['mean_batch_wall_ms'] for r in rr]));lines.append(f'| {B} | dense union FP16 | {ms:.6f} | {ms/B:.6f} |')
lines+=['','All values above include host payload staging through returned top10; they exclude candidate generation, storage, and arrival queueing.','','## Evidence limits','']+['- '+v for v in report['limitations']]+['','Source snapshots: main-v2/source; their SHA256 and binding limits are listed in AUDIT_BIGANN.json. Raw results and answers were read without modification.','']
(P/'AUDIT_BIGANN.md').write_text('\n'.join(lines));print(json.dumps(dict(passed=report['pass'],main_answer_files=len(report['main']),union_answer_files=len(report['union']),graphs=len(report['graphs']),union_runtime_query_instances=report['union_runtime_query_instances'])))
