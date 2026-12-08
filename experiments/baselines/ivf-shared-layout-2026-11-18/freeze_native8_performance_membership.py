"""Fixed existing-validation performance sample, independent of quality/timings."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=ROOT/'resident8/native_validation_custom_v1';O=ROOT/'resident8/ordinary_entrypoint_performance_membership.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
assert not O.exists(),'Frozen membership cannot be overwritten'
summary=json.loads((D/'summary.json').read_text());audit=json.loads((D/'independent_complete_audit.json').read_text());assert summary['complete'] and audit['complete'] and summary['queries']==audit['queries']==2000
routes_path=ROOT/'resident6/validation2000_routes.npz';routes=np.load(routes_path);assert np.array_equal(routes['query_ids'],np.arange(2000));rows={r['qid']:r for r in map(json.loads,(D/'rows.jsonl').read_text().splitlines())};assert set(rows)==set(range(2000));seed=20261121;uniform=np.random.default_rng(seed).choice(2000,64,replace=False).astype('<i8');stress=[111,1793,1572];overlap=sorted(set(map(int,uniform))&set(stress));execution_ids=list(map(int,uniform))+[q for q in stress if q not in set(map(int,uniform))]
def distribution(qids):
 n=np.array([int(routes['sizes'][q]) for q in qids]);return dict(count=len(qids),N_min=int(n.min()),N_max=int(n.max()),N_mean=float(n.mean()),N_median=float(np.median(n)),N_p95=float(np.quantile(n,.95)),N_p99=float(np.quantile(n,.99)),N_sum=int(n.sum()),reference_plan_counts={k:sum(rows[q]['plan']['kind']==k for q in qids) for k in ['full','tiled']})
refs={}
for q in execution_ids:
 p=D/f'q{q:04d}.npz';z=np.load(p);r=rows[q];assert int(z['query_id'])==q;assert np.array_equal(z['cells'],routes['probes'][q]);assert int(z['ends'][-1])==int(routes['sizes'][q])==r['routed_vectors'];pos=z['positions'];assert hashlib.sha256(pos.astype('<i4').tobytes()).hexdigest()==r['native_positions_i32_sha256'];assert hashlib.sha256(pos.astype('<i8').tobytes()).hexdigest()==r['positions_i64_sha256'];refs[str(q)]=dict(qid=q,N=r['routed_vectors'],requested_R=20000,actual_R=r['actual_R'],reference_plan_kind=r['plan']['kind'],npz_path=str(p),npz_sha256=sha(p),positions_i32_sha256=r['native_positions_i32_sha256'],positions_i64_sha256=r['positions_i64_sha256'],selected_original_ids_sha256=r['selected_original_ids_sha256'])
out=dict(scope='Fixed performance membership from existing2000 validation only; no GPU execution, quality/timing-based selection, new queries or confirmation',seed=seed,sampling='numpy default_rng(seed).choice(2000,64,replace=False); preserve sampled order',uniform_query_ids=uniform.tolist(),uniform_ids_i64_sha256=hashlib.sha256(uniform.tobytes()).hexdigest(),stress_query_ids=stress,stress_overlap_with_uniform=overlap,deduplicated_execution_query_ids=execution_ids,aggregation_policy='Population descriptive mean uses exactly uniform64 only; stress results separately. If stress overlaps uniform, keep its one uniform contribution and separate stress label; never append duplicate stress observations to the uniform mean.',uniform_distribution=distribution(uniform.tolist()),stress_distribution=distribution(stress),references=refs,bindings=dict(native_summary_sha256=sha(D/'summary.json'),native_config_sha256=sha(D/'config.json'),native_rows_sha256=sha(D/'rows.jsonl'),native_audit_sha256=sha(D/'independent_complete_audit.json'),routes_sha256=sha(routes_path),source_sha256=sha(__file__)),parity_contract='Actual normal-serving sorted int32 positions must exactly match bound reference set, ordered routes/ends and unchanged immutable raw inputs/integer-L2-originalID tie rule. Only then may existing audited raw quality be reused; mismatches require new actual raw reranking, cannot inherit quality.')
tmp=O.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(O)
compact={k:v for k,v in out.items() if k!='references'};compact['reference_manifest_path']=str(O);compact['reference_manifest_sha256']=sha(O);(ROOT/'resident8/ordinary_entrypoint_performance_membership_compact.json').write_text(json.dumps(compact,indent=2));print(json.dumps(compact,indent=2))
