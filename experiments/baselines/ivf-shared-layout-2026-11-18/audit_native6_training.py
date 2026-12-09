"""Complete-only independent CPU artifact audit. No CUDA or raw reranking."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,struct,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'native_training1917_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):return json.loads(p.read_text())
start=time.monotonic();terminal=load(O/'native_training1917_watchdog_v1/terminal.json');assert terminal['complete'] and terminal['returncode']==0 and terminal['reason'] is None
complete=load(D/'complete.json');assert complete['complete'] and complete['train_queries']==1917 and complete['parity_queries']==82
freeze=O/'native_training1917_root_freeze_v1.json';assert sha(freeze)=='040e5ece423434ea912a8f69cd0c127af1eb3c62b10c7cfed6d5139f3ae1a78b'
F=load(freeze);assert F['authorized']
for name,h in F['source_sha256'].items():assert sha(R/name)==h
for p,h in F['input_sha256'].items():assert sha(p)==h
for p,h in F['reference_file_sha256'].items():assert sha(p)==h
M=O/'training1917_membership_v1/manifest.json';assert sha(M)==F['membership_sha256'];m=load(M)
assert sha(D/'launch_manifest.json')==complete['launch_manifest_sha256'] and sha(D/'parity.json')==complete['parity_sha256'] and sha(D/'rows.jsonl')==complete['rows_sha256']
launch=load(D/'launch_manifest.json');assert launch['freeze_sha256']==sha(freeze) and launch['membership_sha256']==sha(M)
assert launch['source_sha256']==F['source_sha256'] and launch['reference_files']==F['reference_file_sha256']
parity=load(D/'parity.json');assert parity['complete'] and len(parity['rows'])==82
assert sorted(r['qid'] for r in parity['rows'])==F['parity_query_ids']
assert all(r['candidate_equal'] and r['prior_score_hash_equal'] for r in parity['rows'])
assert sum(r['has_prior_score_hash'] for r in parity['rows'])==18
expected_positions={};expected_scores={}
for q in m['uniform64']:
 hashes=[]
 for rep in range(3):
  z=np.load(O/'ordinary_serving_sample64_6_custom_v1'/f'q{q}_pass{rep}.npz');hashes.append(ah(np.sort(z['positions']).astype('i4')))
 assert len(set(hashes))==1;expected_positions[q]=hashes[0]
for row in load(O/'gpu_full_resident_qualified16_6b_r50000.json')['rows']:
 q=row['qid'];z=np.load(O/f'full_native_qualified16_6b_r50000_q{q}.npz');assert ah(z['positions'])==row['selected_sha256']
 expected_positions[q]=ah(np.sort(z['positions']).astype('i4'));expected_scores[q]=row['scores_sha256']
control=O/'native_confirmation_validation_b5c6f9d83db3'
for row in load(control/'results.json')['rows']:
 if row['model']!='pq8x6':continue
 q=row['qid'];z=np.load(control/'pq8x6'/f'q{q}.npz');expected_positions[q]=ah(np.sort(z['r50000_positions']).astype('i4'));expected_scores[q]=row['gpu_scores_sha256']
assert len(expected_positions)==82 and len(expected_scores)==18
for row in parity['rows']:
 q=row['qid'];assert row['positions_sha256']==expected_positions[q]
 if q in expected_scores:assert row['actual_full_gpu_score_sha256']==expected_scores[q]
memory=load(D/'memory.json');assert memory['environment']==F['environment'] and memory['arena']['full_capacity']>=memory['global_routed_bound']
rows=[json.loads(s) for s in (D/'rows.jsonl').read_text().splitlines()];qids=[r['qid'] for r in rows]
assert qids==m['train_query_ids'] and len(set(qids))==1917 and not set(qids)&set(F['parity_query_ids'])
assert not set(qids)&set(m['consumed_confirmation_ids']) and all(0<=q<2000 for q in qids)
paths=sorted((D/'training').glob('*.npz'));assert {p.name for p in paths}=={f'q{q}.npz' for q in qids}
route=np.load(O/'validation2000_routes.npz');counts=np.load('/data/bigann1b-gate/imi-layout.npz')['counts']
assert np.array_equal(route['query_ids'],np.arange(2000))
total=0;ns=[]
for row in rows:
 q=row['qid'];p=D/'training'/f'q{q}.npz';assert sha(p)==row['npz_sha256'];z=np.load(p)
 pos=z['positions'];cells=z['cells'];ends=z['ends'];assert int(z['query_id'])==q and pos.dtype==np.int32 and pos.shape==(50000,)
 assert np.all(pos[1:]>pos[:-1]) and pos[0]>=0 and pos[-1]<row['n']
 assert np.array_equal(cells,route['probes'][q]) and np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])]) and int(ends[-1])==row['n']
 assert ah(pos)==row['positions_sha256'] and ah(cells)==row['route_cells_sha256'] and row['actual_R']==50000
 assert len(row['actual_full_gpu_score_sha256'])==64
 total+=len(pos);ns.append(row['n'])
# Reverify only the frozen training query bytes; do not open any new query row.
h=hashlib.sha256()
with Path('/data/bigann1b-gate/query.bin').open('rb') as f:
 assert struct.unpack('<II',f.read(8))==(10000,128)
 for q in qids:f.seek(8+q*128);b=f.read(128);assert len(b)==128;h.update(b)
assert h.hexdigest()==m['train_query_bytes_sha256']
assert sha(freeze)=='040e5ece423434ea912a8f69cd0c127af1eb3c62b10c7cfed6d5139f3ae1a78b' and sha(D/'rows.jsonl')==complete['rows_sha256']
result=dict(complete=True,source_sha256=sha(__file__),freeze_sha256=sha(freeze),complete_sha256=sha(D/'complete.json'),train_queries=len(rows),candidate_records=total,parity_queries=82,prior_full_score_hash_controls=18,actual_full_score_hash_rows=len(rows),routed_candidates_mean=float(np.mean(ns)),routed_candidates_max=max(ns),full_capacity=memory['arena']['full_capacity'],checks=dict(exact_membership=True,confirmation_and_eval_excluded=True,all_candidate_npz_hashes=True,sorted_unique_positions=True,exact_frozen_routes_and_ends=True,query_byte_hash=True,all_parity_pass=True,full_only_capacity=True),elapsed_seconds=time.monotonic()-start,scope='CPU artifact audit of complete actual-native extraction. Stored full-score hashes are provenance, not an independent recomputation of all training topR. No raw rerank, quality qualification, geometry, bank fit, CUDA context or new query access.')
out=D/'independent_artifact_audit.json';assert not out.exists()
with out.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2),flush=True)
