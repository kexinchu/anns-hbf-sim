"""One remote development-only same-memory selector screen; no heldout query access."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,gc,hashlib,json,socket,struct,subprocess,time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
METHODS=['old','standard','air0','air1','air2','air3'];WIDTHS=[10,20000,50000,100000]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while x:=f.read(8*1024**2):h.update(x)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def atomic(p,v):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
def main():
 assert socket.gethostname()=='kexin-server'
 a=argparse.ArgumentParser();a.add_argument('--freeze',required=True);fp=Path(a.parse_args().freeze);F=load(fp);fh=sha(fp)
 assert F['authorized'] is True and F['methods']==METHODS and F['widths']==WIDTHS
 required={'selector_dev_screen.py','run_selector_dev_screen.py','selector_standard_primitives.py',
  'strong_selector_candidates.py','selector_air_bridge.cpp','selector_air_bridge_v1.so'}
 assert required<=set(F['source_sha256'])
 oldpath=O/'partial_adc64_root_freeze_v1.json';assert sha(oldpath)==F['old_freeze_sha256'];old=load(oldpath)
 def verify():
  assert sha(fp)==fh and sha(oldpath)==F['old_freeze_sha256']
  for n,h in F['source_sha256'].items():assert sha(R/n)==h
  for n,h in old['source_sha256'].items():assert sha(R/n)==h
  for p,h in old['input_sha256'].items():assert sha(p)==h
  for p,s in old['observed_input_stats'].items():assert stat(p)==s
  for p,h in F['library_sha256'].items():assert sha(p)==h
  site=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages')
  assert {str(site/x) for x in ('nvidia/cuda_nvrtc/lib/libnvrtc.so.12',
   'rapids_logger/lib64/librapids_logger.so','librmm/lib64/librmm.so','libcuvs/lib64/libcuvs.so')}<=set(F['library_sha256'])
 verify()
 lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
 D=O/'selector_dev_screen_v1';assert not D.exists();D.mkdir()
 import numpy as np,cupy as cp
 from partial_adc_fixed6 import PARTIAL_SOURCE,exact_partition_topk
 from selector_standard_primitives import precompile
 from strong_selector_candidates import StrongSelector
 from adaptive_native_producer import ResidentProducer,precompile as legacy_compile
 def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
 precompile();legacy_compile()
 full=cp.RawKernel('#define ACTIVE_MASK 255\n'+PARTIAL_SOURCE,'partial_full');full.compile()
 stream=cp.cuda.Stream(non_blocking=True)
 cases=[np.ones(129,'f4'),np.ones(65537,'f4'),np.arange(65537,dtype='f4')%37,
        np.random.default_rng(20261201).random(1048577,dtype=np.float32),
        np.r_[np.zeros(4096,'f4'),np.full(4096,np.finfo('f4').max,'f4')]]
 testrows=[]
 for method in METHODS:
  s=StrongSelector(1048577,100000,stream,method)
  for ci,host in enumerate(cases):
   x=cp.asarray(host);cp.cuda.Device().synchronize()
   for k in sorted({10,min(len(host),100000),min(len(host),50000)}):
    with stream:out=s.select(x,k)
    stream.synchronize();pos=np.sort(cp.asnumpy(out,stream=stream))
    assert np.array_equal(pos,exact_partition_topk(host,k)),(method,ci,k)
    testrows.append(dict(method=method,case=ci,n=len(host),r=k,exact=True))
   del out,x
  ledger=s.ledger();s.close();del s;gc.collect();cp.get_default_memory_pool().free_all_blocks()
  atomic(D/'correctness.json',dict(complete=False,rows=testrows,last_ledger=ledger))
 feature=StrongSelector(1048577,10,stream,'air0',feature_only=True)
 for ci,host in enumerate(cases):
  x=cp.asarray(host);cp.cuda.Device().synchronize()
  with stream:values=feature.nearest10_values(x)
  stream.synchronize();got=cp.asnumpy(values,stream=stream)
  expected_values=host[exact_partition_topk(host,10)]
  assert got.min()==expected_values.min() and got.max()==expected_values.max()
  del x,values
 feature.close();del feature;gc.collect();cp.get_default_memory_pool().free_all_blocks()
 atomic(D/'correctness.json',dict(complete=True,rows=testrows,feature_only_exact=True))
 del cases
 qids=old['cpu_reference_query_ids'];assert len(qids)==8 and qids==F['query_ids']
 layout=np.load(B/'imi-layout.npz');counts=layout['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
 centers=np.load(B/'imi-centers.npz')['centers'];book=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)
 routes=np.load(O/'validation2000_routes.npz');refs={r['qid']:r for r in load(O/'native_training1917_v1/parity.json')['rows']}
 data={}
 with (B/'query.bin').open('rb') as f:
  assert struct.unpack('<II',f.read(8))==(10000,128)
  for qi in qids:
   f.seek(8+qi*128);q=np.frombuffer(f.read(128),'u1').astype('f4');cells=routes['probes'][qi].astype('i8')
   assert counts[cells].sum()>=100000;data[qi]=(cells,q)
 flush=cp.empty(256*1024**2,'u1')
 p=ResidentProducer(6,[O/f'full_pq8x6_file{d}.bin' for d in (0,1)],book,counts,starts,centers,
                   max_r=100000,reserve_bytes=8388608,expected_file_sha=load(O/'full6_complete_audit.json')['file_sha256'])
 scores=cp.empty(p.max_n,'f4');cp.cuda.Device().synchronize()
 common_budget=min(1024**3,p.available());assert common_budget>512*1024**2+8*1024**2
 def adc():full((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,scores))
 dev=cp.cuda.runtime.getDeviceProperties(0)
 env=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=dev['name'].decode(),device_total_bytes=int(dev['totalGlobalMem']))
 assert env==old['environment']
 rows=[];ledgers=[];expected={};feature_reference={};feature_rows=[]
 for method in METHODS:
  s=StrongSelector(p.max_n,100000,p.stream,method,budget_bytes=common_budget);cp.cuda.Device().synchronize();p.snap('selector_'+method)
  for qi in qids:
   cells,q=data[qi];p.prepare(cells,q)
   with p.stream:p.setup();adc()
   p.stream.synchronize();host=cp.asnumpy(scores[:p.n],stream=p.stream)
   assert ah(host)==refs[qi]['actual_full_gpu_score_sha256']
   if qi not in expected:expected[qi]={k:exact_partition_topk(host,k) for k in WIDTHS}
   feature_reference[qi]=[float(host[expected[qi][10]].min()),float(host[expected[qi][10]].max())]
   for k in WIDTHS:
    with p.stream:out=s.select(scores[:p.n],k)
    p.stream.synchronize();assert np.array_equal(np.sort(cp.asnumpy(out,stream=p.stream)),expected[qi][k])
   del host,out
  events=[cp.cuda.Event() for _ in range(4)]
  for rep in range(3):
   for qi in qids:
    for k in WIDTHS[rep%4:]+WIDTHS[:rep%4]:
     cells,q=data[qi];flush.fill(rep+1);cp.cuda.Device().synchronize()
     t=time.perf_counter();p.prepare(cells,q)
     with p.stream:p.setup();adc();out=s.select(scores[:p.n],k)
     p.stream.synchronize();wall=(time.perf_counter()-t)*1000
     got=np.sort(cp.asnumpy(out,stream=p.stream));assert np.array_equal(got,expected[qi][k])
     flush.fill(rep+2);cp.cuda.Device().synchronize();p.prepare(cells,q)
     with p.stream:
      events[0].record();p.setup();events[1].record();adc();events[2].record()
      out=s.select(scores[:p.n],k);events[3].record()
     events[-1].synchronize();assert np.array_equal(np.sort(cp.asnumpy(out,stream=p.stream)),expected[qi][k])
     phases=[float(cp.cuda.get_elapsed_time(events[i],events[i+1])) for i in range(3)]
     rows.append(dict(method=method,qid=qi,r=k,repeat=rep,n=p.n,wall_ms=wall,
      setup_lut_ms=phases[0],adc_ms=phases[1],selection_ms=phases[2],positions_sha256=ah(got)))
     with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(rows[-1])+'\n');f.flush();os.fsync(f.fileno())
   if method.startswith('air'):
    for qi in qids:
     cells,q=data[qi];p.prepare(cells,q)
     with p.stream:p.setup();adc()
     p.stream.synchronize();flush.fill(rep+3);cp.cuda.Device().synchronize()
     t=time.perf_counter()
     with p.stream:values=s.nearest10_values(scores[:p.n])
     p.stream.synchronize();wall=(time.perf_counter()-t)*1000
     got=cp.asnumpy(values,stream=p.stream)
     assert [float(got.min()),float(got.max())]==feature_reference[qi]
     flush.fill(rep+4);cp.cuda.Device().synchronize()
     with p.stream:
      events[0].record();values=s.nearest10_values(scores[:p.n]);events[1].record()
     events[1].synchronize();got=cp.asnumpy(values,stream=p.stream)
     assert [float(got.min()),float(got.max())]==feature_reference[qi]
     feature_rows.append(dict(qid=qi,repeat=rep,method=method,n=p.n,
      wall_ms=wall,cuda_ms=float(cp.cuda.get_elapsed_time(events[0],events[1])),
      exact_first_tenth=True,scope='BareAIR10 value return; downstream reduction/feature transfer/inference not included.'))
  if method.startswith('air'):del values
  ledgers.append(s.ledger());s.close();del s,out,events;gc.collect();cp.get_default_memory_pool().free_all_blocks()
  print('METHOD_COMPLETE',method,flush=True)
 verify();assert len(rows)==576 and len(feature_rows)==96
 atomic(D/'feature_rows.json',dict(complete=True,rows=feature_rows))
 atomic(D/'complete.json',dict(complete=True,freeze_sha256=fh,rows=576,query_ids=qids,
  rows_sha256=sha(D/'rows.jsonl'),ledgers=ledgers,producer_ledger=p.ledger,
  feature_rows_sha256=sha(D/'feature_rows.json'),
  common_selector_budget_bytes=common_budget,
  scope='Eight exposed N-stratified development queries, same6GB index and specialized full8 ADC, exact ties, common1GiB selector cap bounded by actual free memory; no global strongest or heldout claim.'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
