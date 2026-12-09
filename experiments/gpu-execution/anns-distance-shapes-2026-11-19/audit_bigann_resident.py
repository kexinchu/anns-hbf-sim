"""CPU-only addendum; reads all archived resident outputs and preserves source."""
import json,hashlib,argparse,shutil,datetime
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();P=Path(a.root);D=P/'bigann-resident-confirm'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
j=json.loads((D/'results.json').read_text());assert j['complete'];ref=np.load(P/'bigann-data/reference_keys.npy')[128:];assert ref.shape==(896,10)
r=dict(pass_status=True,audit_script_sha256=sha(__file__),audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),results_sha256=sha(D/'results.json'),sources=[],rows=[],limitations=[])
for f,expected in [('bigann_resident_confirmation.py',j['benchmark_sha256']),('bigann_kernels.cu',j['kernel_sha256'])]:
 src=P/f;assert sha(src)==expected;dst=D/'source'/f;dst.parent.mkdir(exist_ok=True)
 if dst.exists():assert sha(dst)==expected
 else:shutil.copy2(src,dst)
 r['sources'].append(dict(file=str(dst),sha256=sha(dst),binding='resident results hash'))
f='grouped_blas.py';src=P/f;dst=D/'source'/f
if dst.exists():assert sha(dst)==sha(src)
else:shutil.copy2(src,dst)
r['sources'].append(dict(file=str(dst),sha256=sha(dst),binding='contemporaneous deployed helper; no helper hash in resident results'))
assert len(j['tuning'])==4 and len(j['rows'])==48
for B in (1,8,32,128):
 t=next(z for z in j['tuning'] if z['batch']==B);assert t['first_query_row']==0 and t['query_count']==B and len(t['rounds'])==9
 for times in t['rounds'].values():assert len(times)==5 and np.all(np.isfinite(times)) and min(times)>0
 best=min(t['rounds'],key=lambda v:np.median(t['rounds'][v]));assert best==t['chosen']
 rr=[z for z in j['rows'] if z['batch']==B];assert len(rr)==12 and {z['variant'] for z in rr}=={best,'grouped_f32','batched_f32','batched_f16'}
 for v in sorted({z['variant'] for z in rr}):
  ss=sorted([z for z in rr if z['variant']==v],key=lambda z:z['repeat']);assert [z['repeat'] for z in ss]==[0,1,2];files=[];tt=[]
  for z in ss:
   assert z['exact_reference_equal'] and z['scope']=='GPU_resident_all896_confirmation_after_32MiB_touch'
   times=z['graph_gpu_span_ms'];assert len(times)==896//B and np.all(np.isfinite(times)) and min(times)>0;tt+=times
   f=D/f'answers_b{B}_{v}_r{z["repeat"]}.npy';out=np.load(f);assert out.shape==ref.shape and out.dtype==np.uint64 and np.array_equal(out,ref)
   files.append(dict(file=f.name,sha256=sha(f),repeat=z['repeat'],query_range=[128,1024],exact_equal=True))
  r['rows'].append(dict(batch=B,variant=v,tuning_chosen=v==best,tuning_query_range=[0,B],tuning_median_ms=float(np.median(t['rounds'][best])) if v==best else None,archived_outputs=files,confirmed_query_instances=2688,timing_samples=len(tt),mean_batch_gpu_ms=float(np.mean(tt)),mean_per_query_gpu_ms=float(np.mean(tt)/B),per_repeat_batch_means_ms=[float(np.mean(z['graph_gpu_span_ms'])) for z in ss]))
r['limitations']=['Resident selection uses the first B queries at row0 (B=1/8/32/128), five repeated graph samples per dedicated variant and minimum median. These are within first128; it does not tune on all128 at B<128. All896 confirmation queries are disjoint.', 'All48 answer files (43008 query outputs) match original exact keys; each variant/B has 3 complete896-query repetitions. Per-batch timing index maps to row128 + index*B by hash-bound source loop; results rows do not explicitly store per-batch query IDs.', 'Graph includes layout/conversion, distance and complete top10 selection. H2D, D2H, host copying, graph construction and fixed-shape metadata are outside. Timed graph event nodes are inside graph; this is GPU service span, not profiler kernel-sum or endpoint wall.', '32MiB touch precedes every replay on same stream and outside event interval; this is a cache perturbation, not proof of cold hardware cache. No NVMe/HBF supply, candidate generation or batching-arrival latency included.', 'Fixed variant order rotates by repeat; measurements are sequential and share GPU clock/thermal history. Strongest measured dedicated choice is restricted to implemented9 variants, not universal optimality.', 'Resident benchmark/kernel SHA match saved source; grouped helper is contemporaneous snapshot and not hash-bound in resident result.']
(P/'AUDIT_BIGANN_RESIDENT.json').write_text(json.dumps(r,indent=2))
base=json.loads((P/'AUDIT_BIGANN.json').read_text());base['resident_confirmation']=r;base['limitations']=[x.replace('Main later resident-confirmation and INT8 are not included in this checkpoint.','The resident_confirmation addendum separately audits full896 resident measurements; INT8 remains outside this checkpoint.') for x in base['limitations']];(P/'AUDIT_BIGANN.json').write_text(json.dumps(base,indent=2))
md=['## Full resident confirmation addendum','','Passed: all48 answer arrays and all3 repetitions match original reference rows128:1024. Frozen choices match minimum median of five calibration graph samples on first B queries.','','| B | Method | Mean batch GPU ms | Mean per-query GPU us |','|---:|---|---:|---:|']
for z in r['rows']:md.append(f'| {z["batch"]} | {z["variant"]} | {z["mean_batch_gpu_ms"]:.6f} | {z["mean_per_query_gpu_ms"]*1000:.6f} |')
md+=['']+['- '+x for x in r['limitations']]+[''];text='\n'.join(md);(P/'AUDIT_BIGANN_RESIDENT.md').write_text(text)
f=P/'AUDIT_BIGANN.md';prior=f.read_text().split('\n## Full resident confirmation addendum')[0];prior=prior.replace('Main later resident-confirmation and INT8 are not included in this checkpoint.','Full896 resident measurements are audited in the addendum below; INT8 remains outside this checkpoint.');f.write_text(prior+'\n'+text)
print(json.dumps(dict(passed=True,answer_files=48,query_outputs=48*896,frozen={z['batch']:z['chosen'] for z in j['tuning']})))
