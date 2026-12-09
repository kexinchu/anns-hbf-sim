"""Frozen full-only ordinary6B extraction. Requires explicit root authorization."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,subprocess,time,struct
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def filehash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,obj):
 tmp=p.with_suffix('.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2);f.flush();os.fsync(f.fileno())
 tmp.replace(p)
a=argparse.ArgumentParser();a.add_argument('--freeze',required=True);args=a.parse_args();freeze=Path(args.freeze);F=load(freeze)
assert F['authorized'] is True and F['policy']==dict(bits=6,R=50000,method='custom',driver_reserve_bytes=8388608,rmm_limit_bytes=0,full_only=True)
required_sources={'extract_native6_training.py','run_native6_training.py','ordinary_serving.py','adaptive_native_producer.py','bounded_select.py','tiled_select.py','radix_select.py'}
assert required_sources<=set(F['source_sha256'])
assert F['source_sha256'][Path(__file__).name]==filehash(Path(__file__))
for name,h in F['source_sha256'].items():assert filehash(R/name)==h
M=O/'training1917_membership_v1/manifest.json';assert filehash(M)==F['membership_sha256'];m=load(M);assert m['complete'] and m['train_queries']==1917
for path,h in m['inputs'].items():assert filehash(Path(path))==h
consumed=load(O/'native_confirmation/results.json');assert consumed['complete'] and len(consumed['config']['query_ids'])==1024
assert m['train_query_ids']==sorted(m['train_query_ids']) and not set(m['train_query_ids'])&set(m['excluded_validation_ids'])
lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip(),'GPU already has a compute owner'
D=O/'native_training1917_v1';assert not D.exists();D.mkdir()
start=time.monotonic()
def bounds():
 assert time.monotonic()-start<1800,'wall limit; preserve partial, no retry'
 status=Path('/proc/self/status').read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
 assert rss<=12*1024**3,'host RSS limit'
 assert sum(p.stat().st_size for p in D.rglob('*') if p.is_file())<=2*1024**3,'output limit'
def check_sources():
 assert filehash(freeze)==freezehash and filehash(M)==F['membership_sha256']
 for name,h in F['source_sha256'].items():assert filehash(R/name)==h
freezehash=filehash(freeze)
ordinary_path=O/'ordinary_serving_sample64_6_custom_v1/results.json';qual_path=O/'gpu_full_resident_qualified16_6b_r50000.json'
complete_path=O/'full_pq8x6_complete.json';audit_path=O/'full6_complete_audit.json';routepath=O/'validation2000_routes.npz'
required_inputs=[ordinary_path,qual_path,complete_path,audit_path,routepath,O/'native_confirmation_validation_b5c6f9d83db3/results.json',O/'pq8x6_centroids_canonical.npy',O/'pq8x6.faiss',B/'imi-layout.npz',B/'imi-centers.npz']
assert set(map(str,required_inputs))<=set(F['input_sha256'])
for p,h in F['input_sha256'].items():assert filehash(Path(p))==h
ordinary=load(ordinary_path);qualified=load(qual_path);complete=load(complete_path);audit=load(audit_path)
assert ordinary['complete'] and complete['complete'] and complete['vectors_done']==complete['expected_vectors']==1000000000
assert len(set(m['uniform64']))==64 and len(set(m['qualified16']))==16
assert m['uniform64']==ordinary['config']['qids'] and m['qualified16']==[r['qid'] for r in qualified['rows']]
assert F['environment']==ordinary['config']['environment']
assert audit['exact_parity'] and audit['immutable_sources_pass'] and audit['sampled_cells']==256
import numpy as np
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
centers=np.load(B/'imi-centers.npz')['centers'];bookpath=O/'pq8x6_centroids_canonical.npy';book=np.load(bookpath).reshape(8,64,16)
assert sha(book)=='bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'
assert filehash(O/'pq8x6.faiss')==complete['codebook_sha256']
assert filehash(B/'imi-layout.npz')==complete['layout_sha256'] and filehash(B/'imi-centers.npz')==complete['centers_sha256']
routes=np.load(routepath);assert np.array_equal(routes['query_ids'],np.arange(2000));ri={int(q):i for i,q in enumerate(routes['query_ids'])}
paths=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
observed=[*paths,bookpath,B/'imi-layout.npz',B/'imi-centers.npz',B/'query.bin',routepath,complete_path,audit_path]
def stats():return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in observed}
provenance=stats();assert provenance[str(B/'query.bin')]=={k:m['query_provenance'][k] for k in ['bytes','mtime_ns']}
q64=m['uniform64'];reference={};reference_files={};score_controls={}
for qi in q64:
 for rep in range(3):
  path=O/f'ordinary_serving_sample64_6_custom_v1/q{qi}_pass{rep}.npz';reference_files[str(path)]=filehash(path);z=np.load(path)
  pos=z['positions'];row=next(r for r in ordinary['rows'] if r['qid']==qi and r['repeat']==rep)
  assert sha(pos)==row['positions_i32_sha256'] and row['candidate_set_equal'] and int(z['query_id'])==qi
  if rep==0:reference[qi]=dict(positions=pos.copy(),cells=z['cells'].copy(),ends=z['ends'].copy())
  else:assert all(np.array_equal(z[k],reference[qi][k]) for k in ['positions','cells','ends'])
for row in qualified['rows']:
 qi=row['qid'];path=O/f'full_native_qualified16_6b_r50000_q{qi}.npz';reference_files[str(path)]=filehash(path);z=np.load(path)
 assert qi not in reference and qi in m['excluded_validation_ids']
 assert sha(z['positions'])==row['selected_sha256']
 reference[qi]={k:z[k].copy() for k in ['positions','cells','ends']}
 # Qualified V6 files retain selector output order; ordinary serving canonically sorts positions.
 reference[qi]['positions']=np.sort(reference[qi]['positions']).astype('i4');score_controls[qi]=row['scores_sha256']
# q111/q354 are existing native cap/interface controls, also excluded from training.
controlpath=O/'native_confirmation_validation_b5c6f9d83db3/results.json';control=load(controlpath)
reference_files[str(controlpath)]=filehash(controlpath)
for row in control['rows']:
 if row['model']!='pq8x6':continue
 qi=row['qid'];assert qi in [111,354] and qi not in reference
 path=controlpath.parent/'pq8x6'/f'q{qi}.npz';reference_files[str(path)]=filehash(path);z=np.load(path)
 reference[qi]=dict(positions=z['r50000_positions'].copy(),cells=z['route_cells'].copy(),ends=z['ends'].copy());score_controls[qi]=row['gpu_scores_sha256']
assert set(reference)==set(q64)|set(m['qualified16'])|{111,354}
assert len(reference)==82 and sorted(reference)==F['parity_query_ids']
assert F['parity_count']==82 and F['uniform_parity_count']==64
assert set(reference_files)==set(F['reference_file_sha256'])
assert reference_files==F['reference_file_sha256']
cases={};querydigest=hashlib.sha256()
with (B/'query.bin').open('rb') as f:
 assert struct.unpack('<II',f.read(8))==(10000,128)
 for qi in sorted(set(reference)|set(m['train_query_ids'])):
  assert 0<=qi<2000;f.seek(8+qi*128);qb=f.read(128);assert len(qb)==128
  if qi in m['train_query_ids']:querydigest.update(qb)
  cells=routes['probes'][ri[qi]].astype('i8').copy();ends=np.r_[0,np.cumsum(counts[cells])]
  if qi in reference:assert np.array_equal(cells,reference[qi]['cells']) and np.array_equal(ends,reference[qi]['ends'])
  assert int(ends[-1])>=50000;cases[qi]=(cells,np.frombuffer(qb,'u1').astype('f4'),ends)
assert querydigest.hexdigest()==m['train_query_bytes_sha256']
launch=dict(freeze_sha256=freezehash,membership_sha256=F['membership_sha256'],source_sha256=F['source_sha256'],reference_files=reference_files,provenance=provenance,limits=dict(wall_seconds=1800,host_rss_bytes=12*1024**3,output_bytes=2*1024**3),scope='Actual training candidates only; full64 and excluded diagnostic parity precede all training outputs. No raw rerank or timing/E2E claim.')
atomic(D/'launch_manifest.json',launch);bounds()
import cupy as cp
from adaptive_native_producer import ResidentProducer
from ordinary_serving import OrdinaryServing
device=cp.cuda.runtime.getDeviceProperties(0);env=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=device['name'].decode(),device_total_bytes=int(device['totalGlobalMem']))
assert env==F['environment'],'environment drift'
p=ResidentProducer(6,paths,book,counts,starts,centers,max_r=50000,reserve_bytes=8388608,expected_file_sha=audit['file_sha256']);s=OrdinaryServing(p,50000,'custom',0)
assert s.full_capacity>=p.max_n,'Full-only capacity gate failed; no tiled fallback'
atomic(D/'memory.json',dict(environment=env,arena=s.memory(),global_routed_bound=p.max_n,ledger=p.ledger))
def run(qi):
 bounds();assert stats()==provenance
 cells,q,ends=cases[qi];s.run(cells,q);p.stream.synchronize();assert s.last_kind=='full'
 got=s.positions();assert got.shape==(50000,) and len(np.unique(got))==50000 and got.min()>=0 and got.max()<p.n
 # BoundedWorkspace only reads scores (const float*); no tiled merge modifies this full-path buffer.
 scores=cp.asnumpy(s.w.candidates[:p.n],stream=p.stream);assert np.isfinite(scores).all() and (scores>=0).all()
 return got,sha(scores),cells,ends
parity=[];rows=[]
try:
 for qi in q64+[q for q in sorted(reference) if q not in set(q64)]:
  got,h,cells,ends=run(qi);equal=np.array_equal(got,reference[qi]['positions']);score_equal=qi not in score_controls or h==score_controls[qi]
  parity.append(dict(qid=qi,positions_sha256=sha(got),actual_full_gpu_score_sha256=h,candidate_equal=equal,prior_score_hash_equal=score_equal,has_prior_score_hash=qi in score_controls))
  atomic(D/'parity.json',dict(complete=False,rows=parity));assert equal and score_equal,'Parity failed; preserve, no training outputs'
 assert len(parity)==82
 atomic(D/'parity.json',dict(complete=True,rows=parity));T=D/'training';T.mkdir()
 for qi in m['train_query_ids']:
  got,h,cells,ends=run(qi);out=T/f'q{qi}.npz';tmp=T/f'q{qi}.tmp'
  with tmp.open('wb') as f:np.savez_compressed(f,positions=got,cells=cells,ends=ends,query_id=qi);f.flush();os.fsync(f.fileno())
  tmp.replace(out);row=dict(qid=qi,n=int(ends[-1]),actual_R=50000,positions_sha256=sha(got),route_cells_sha256=sha(cells),actual_full_gpu_score_sha256=h,npz_sha256=filehash(out));rows.append(row)
  with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
  if len(rows)%128==0:print('TRAIN_ROWS',len(rows),flush=True)
 check_sources();assert stats()==provenance
 for path,h in reference_files.items():assert filehash(Path(path))==h
 for path,h in F['input_sha256'].items():assert filehash(Path(path))==h
 assert [r['qid'] for r in rows]==m['train_query_ids']
 atomic(D/'complete.json',dict(complete=True,train_queries=len(rows),parity_queries=len(parity),launch_manifest_sha256=filehash(D/'launch_manifest.json'),parity_sha256=filehash(D/'parity.json'),rows_sha256=filehash(D/'rows.jsonl'),elapsed_seconds=time.monotonic()-start,ledger=p.ledger,scope=launch['scope']))
 print('COMPLETE',flush=True)
finally:s.close()
