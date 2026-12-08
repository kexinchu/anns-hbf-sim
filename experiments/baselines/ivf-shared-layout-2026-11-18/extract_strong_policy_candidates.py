"""Remote-only fixed-selector train/cal/test candidate and paid-feature extraction.
No quality labels are read. Each phase has a frozen input/source manifest.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,struct,subprocess,time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate');O=R/'resident6'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def save(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);a=ap.parse_args();F=load(a.freeze);fh=sha(a.freeze)
 assert F['authorized'] and F['r_values']==[20000,50000,100000] and F['passes']==3
 assert {'extract_strong_policy_candidates.py','strong_selector.py','strong_policy_features.py','partial_adc_fixed6.py','adaptive_native_producer.py','bounded_select.py','radix_select.py'}<=set(F['source_sha256'])
 required={F['membership_path'],F['routes_path'],str(B/'imi-layout.npz'),str(B/'imi-centers.npz'),str(B/'query.bin'),str(O/'pq8x6_centroids_canonical.npy'),str(O/'full6_complete_audit.json'),str(O/'native_training1917_v1/parity.json'),str(O/'validation2000_routes.npz')}
 assert required<=set(F['input_sha256'])
 assert {str(O/f'full_pq8x6_file{d}.bin') for d in (0,1)}<=set(F['input_stats'])
 def check():
  assert sha(a.freeze)==fh
  for name,h in F['source_sha256'].items():assert sha(R/name)==h
  for p,h in F['input_sha256'].items():assert sha(p)==h
  for p,s in F['input_stats'].items():assert stat(p)==s
 check()
 lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
 import numpy as np,cupy as cp
 from adaptive_native_producer import ResidentProducer
 from partial_adc_fixed6 import PARTIAL_SOURCE,exact_partition_topk
 from strong_selector import StrongSelector
 from strong_policy_features import geometry_features,runtime_features,assemble_features
 selection_policy=load(O/'strong_selector_policy_v1.json')
 exact_ties=selection_policy['selection_semantics']=='exact_score_index'
 assert exact_ties or selection_policy['selection_semantics']=='arbitrary_boundary_ties'
 def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
 qids=F['query_ids'];assert len(qids)==len(set(qids))
 membership=load(F['membership_path'])
 assert F['phase'] in ('development','test')
 assert qids==(membership['train_ids']+membership['calibration_ids'] if F['phase']=='development' else membership['test_ids'])
 routes=np.load(F['routes_path']);ri={int(q):i for i,q in enumerate(routes['query_ids'])}
 assert all(q in ri for q in qids)
 counts=np.load(B/'imi-layout.npz')['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
 centers=np.load(B/'imi-centers.npz')['centers'];book=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)
 kernel=cp.RawKernel('#define ACTIVE_MASK 255\n'+PARTIAL_SOURCE,'partial_full');kernel.compile()
 cp.cuda.Device().synchronize();cp.get_default_memory_pool().free_all_blocks()
 flush=cp.empty(256*1024**2,'u1')
 p=ResidentProducer(6,[O/f'full_pq8x6_file{d}.bin' for d in (0,1)],book,counts,starts,centers,max_r=100000,reserve_bytes=8388608,expected_file_sha=load(O/'full6_complete_audit.json')['file_sha256'])
 scores=cp.empty(p.max_n,'f4');selector=StrongSelector(p.max_n,100000,p.stream)
 cp.cuda.Device().synchronize()
 D=Path(F['output']);assert not D.exists();D.mkdir()
 save(D/'manifest.json',dict(freeze_sha256=fh,query_ids=qids,source_sha256=F['source_sha256'],scope='Candidate and runtime feature extraction; no heldout labels or fitting'))
 save(D/'memory.json',dict(producer=p.ledger,scores_bytes=scores.nbytes,flush_bytes=flush.nbytes,selector=selector.ledger(),max_n=p.max_n))
 events=[cp.cuda.Event() for _ in range(5)]
 cases={}
 with (B/'query.bin').open('rb') as f:
  assert struct.unpack('<II',f.read(8))==(10000,128)
  for qi in qids:
   f.seek(8+128*qi);q=np.frombuffer(f.read(128),'u1').astype('f4');cells=routes['probes'][ri[qi]].astype('i8');ends=np.r_[0,np.cumsum(counts[cells])]
   assert ends[-1]>=100000;cases[qi]=(q,cells,ends)
 def adc():kernel((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,scores))
 def features(q,cells):
  # CPU query and centroid features are paid in controller_time; runtime top10 is GPU work.
  geom=geometry_features(q,cells,centers)
  runtime=runtime_features(selector,scores[:p.n],p.stream)
  return assemble_features(q,geom,runtime,p.n)
 # Full8 specialized score correctness checked against original score hashes on exposed controls.
 refs={x['qid']:x for x in load(O/'native_training1917_v1/parity.json')['rows']}
 for qi in F['parity_query_ids']:
  z=np.load(O/'validation2000_routes.npz');cells=z['probes'][qi].astype('i8')
  with (B/'query.bin').open('rb') as f:f.seek(8+128*qi);q=np.frombuffer(f.read(128),'u1').astype('f4')
  p.prepare(cells,q)
  with p.stream:p.setup();adc();selected=selector.select(scores[:p.n],50000)
  p.stream.synchronize();host=cp.asnumpy(scores[:p.n],stream=p.stream);pos=np.sort(cp.asnumpy(selected,stream=p.stream))
  assert ah(host)==refs[qi]['actual_full_gpu_score_sha256']
  if exact_ties:assert ah(pos)==refs[qi]['positions_sha256']
 q,cells,_=cases[qids[0]];p.prepare(cells,q)
 with p.stream:p.setup();adc()
 for r in (10,20000,50000,100000):
  with p.stream:selector.select(scores[:p.n],r)
 p.stream.synchronize();features(q,cells)
 rows=[];feature_rows={};expected={};candidate_hashes={}
 for rep in range(3):
  for qi in qids:
   q,cells,ends=cases[qi]
   for r in F['r_values']:
    flush.fill(rep+1);cp.cuda.Device().synchronize();start=time.perf_counter_ns();p.prepare(cells,q)
    with p.stream:p.setup();adc();selected=selector.select(scores[:p.n],r)
    p.stream.synchronize();wall_us=(time.perf_counter_ns()-start)/1000
    pos=np.sort(cp.asnumpy(selected,stream=p.stream));host=cp.asnumpy(scores[:p.n],stream=p.stream)
    ph=ah(pos);sh=ah(host)
    if rep==0:
     if exact_ties:assert np.array_equal(pos,exact_partition_topk(host,r))
     else:
      threshold=np.partition(host,r-1)[r-1]
      assert len(np.unique(pos))==r and pos[0]>=0 and pos[-1]<len(host)
      assert np.all(host[pos]<=threshold) and np.count_nonzero(host[pos]<threshold)==np.count_nonzero(host<threshold)
     expected[qi,r]=(ph,sh)
     dest=D/f'q{qi}_r{r}.npz';np.savez(dest,query_id=qi,r=r,positions=pos,cells=cells,ends=ends)
     candidate_hashes[dest.name]=sha(dest)
    else:assert (ph,sh)==expected[qi,r]
    # Feature path measured separately, same actual score array; no score export used as feature.
    ft=time.perf_counter_ns();x=features(q,cells);feature_us=(time.perf_counter_ns()-ft)/1000
    if qi in feature_rows:assert np.array_equal(feature_rows[qi],x)
    else:feature_rows[qi]=x
    # Independent device-stage diagnostic. Does not replace ordinary wall.
    p.prepare(cells,q)
    with p.stream:
     events[0].record();p.setup();events[1].record();adc();events[2].record();selected=selector.select(scores[:p.n],r);events[3].record()
    events[3].synchronize()
    assert ah(np.sort(cp.asnumpy(selected,stream=p.stream)))==ph
    row=dict(qid=qi,R=r,repeat=rep,N=p.n,wall_us=wall_us,feature_us=feature_us,positions_sha256=ph,scores_sha256=sh,
       setup_us=1000*cp.cuda.get_elapsed_time(events[0],events[1]),adc_us=1000*cp.cuda.get_elapsed_time(events[1],events[2]),selection_us=1000*cp.cuda.get_elapsed_time(events[2],events[3]))
    rows.append(row)
    with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
   print('EXTRACTED',rep,qi,flush=True)
 np.savez(D/'features.npz',query_ids=np.array(qids),X=np.array([feature_rows[q] for q in qids]))
 check();assert len(rows)==9*len(qids)
 for name,h in candidate_hashes.items():assert sha(D/name)==h
 save(D/'complete.json',dict(complete=True,freeze_sha256=fh,query_ids=qids,rows=len(rows),rows_sha256=sha(D/'rows.jsonl'),features_sha256=sha(D/'features.npz'),candidate_sha256=candidate_hashes,selector_ledger=selector.ledger(),scope='Uninstrumented producer and separately paid feature measurements; not closed-loop policy or measured HBF E2E'))
if __name__=='__main__':main()
