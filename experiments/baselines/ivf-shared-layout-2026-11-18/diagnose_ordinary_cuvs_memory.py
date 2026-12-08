"""Existing-validation native producer audit. No fresh confirmation. Build gates first."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,gc,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[6,8],required=True);p.add_argument('--qids',default='1793,111');p.add_argument('--widths',default='20000');p.add_argument('--workspace-cap-mib',type=int);p.add_argument('--repeats',type=int,default=5);p.add_argument('--tag',required=True);p.add_argument('--method',choices=['custom','cuvs'],required=True);p.add_argument('--phase',choices=['interface','sample64','stress'],default='interface');p.add_argument('--manifest',required=True);p.add_argument('--driver-reserve-mib',type=int,default=8);p.add_argument('--rmm-limit-mib',type=int,default=0);a=p.parse_args();ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');bits=a.bits
membership=json.loads(Path(a.manifest).read_text())
assert hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020','independently frozen membership mismatch'
assert membership['seed']==20261121 and len(membership['uniform_query_ids'])==64 and len(set(membership['uniform_query_ids']))==64
assert membership['stress_query_ids']==[111,1793,1572]
assert a.workspace_cap_mib is None and a.driver_reserve_mib>=1
assert (a.method=='custom' and a.rmm_limit_mib==0) or (a.method=='cuvs' and a.rmm_limit_mib>0)
a.qids=','.join(map(str,[1793,111] if a.phase=='interface' else membership['uniform_query_ids'] if a.phase=='sample64' else membership['stress_query_ids']))
# Do not import GPU modules, map/read code outputs, or execute any query before both gates.
index=O if bits==6 else ROOT/'resident8';complete_path=index/f'full_pq8x{bits}_complete.json';audit_path=index/f'full{bits}_complete_audit.json'
assert complete_path.is_file() and audit_path.is_file(),'complete and independent audit gates required'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text());assert complete.get('complete') is True and audit.get('exact_parity') is True and audit.get('immutable_sources_pass') is True,'build/audit not qualified';hashes=audit['file_sha256'];paths=[index/f'full_pq8x{bits}_file{d}.bin' for d in (0,1)];assert all(p.name in hashes for p in paths)
assert complete.get('vectors_done')==complete.get('expected_vectors')==1000000000 and audit.get('sampled_cells')==256,'full1B scope/audit mismatch'
import numpy as np,cupy as cp
from adaptive_native_producer import ResidentProducer
from ordinary_serving import OrdinaryServing
if a.method=='cuvs':
 from cuvs_native_producer import GATHER,LIB
 GATHER.compile()
qids=[int(q) for q in a.qids.split(',')];widths=[int(k) for k in a.widths.split(',')];assert all(0<=q<2000 for q in qids) and len(set(qids))==len(qids);assert all(0<k<=(50000 if bits==6 else 20000) for k in widths)
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);bookpath=O/'pq8x6_centroids_canonical.npy' if bits==6 else O/'pq8bit/centroids_canonical.npy';books=np.load(bookpath).reshape(8,1<<bits,16)
assert int(counts.sum())==1000000000
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if bits==6:assert sha(books)==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256']
else:assert sha(books)=='4fc468ad8a25aa7750226be721dce08930a9fb79fcaee5755fb93f29d1db8ef6'
faiss_book=O/'pq8x6.faiss' if bits==6 else O/'pq8bit/pq8x8.faiss'
assert filehash(B/'imi-layout.npz')==complete['layout_sha256'],'layout does not match encoded files'
assert filehash(B/'imi-centers.npz')==complete['centers_sha256'],'centers do not match encoded files'
assert filehash(faiss_book)==complete['codebook_sha256'],'codebook does not match encoded files'
route_path=O/'validation2000_routes.npz';frozen_routes=np.load(route_path);route_index={int(q):i for i,q in enumerate(frozen_routes['query_ids'])}
input_paths=[*paths,bookpath,faiss_book,B/'imi-layout.npz',B/'imi-centers.npz',B/'query.bin',complete_path,audit_path,route_path]
def input_provenance():return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in input_paths}
provenance=input_provenance()
D=index/('ordinary_serving_'+a.tag);D.mkdir(exist_ok=True);sourcehash={name:filehash(ROOT/name) for name in ('adaptive_native_producer.py','ordinary_serving.py','cuvs_native_producer.py',Path(__file__).name,'bounded_select.py','tiled_select.py','radix_select.py')};config=dict(bits=bits,qids=qids,widths=widths,budget_cap_mib=a.workspace_cap_mib,source_hashes=sourcehash,complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),book_sha256=sha(books),scope='Existingvalidation diagnostic; actualfullcorpusGPU residency. Rawrecord/distance/index staging allocated but rawrefinement/overlap unexecuted. Forced6Bbudget is interface control, notbest6Bpath. No freshconfirmation orE2E.')
config.update(file_provenance=provenance,frozen_routes_sha256=filehash(route_path),layout_sha256=filehash(B/'imi-layout.npz'),centers_sha256=filehash(B/'imi-centers.npz'),scope='Actual full-corpus producer on existing validation queries; forced workspace only when cap supplied. Raw staging allocated, not executed. No fresh confirmation, timing-sample quality qualification or E2E claim.',positions_hash_dtype='little-endian int32 for main and sequence')

assert widths==([50000] if bits==6 else [20000])
assert not (D/'results.json').exists(),'immutable result destination'
config.update(method=a.method,phase=a.phase,manifest_sha256=filehash(Path(a.manifest)),driver_reserve_bytes=a.driver_reserve_mib*1024**2,rmm_limit_bytes=a.rmm_limit_mib*1024**2,scope='Ordinary single-flight reused workspace; already-routed CPU input through GPU candidate-ready wall, dynamic prepare/control included; diagnostic CPU exports excluded; no graph cache or HBF frontend/E2E claim')
device=cp.cuda.runtime.getDeviceProperties(0)
config['environment']=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=device['name'].decode(),device_total_bytes=int(device['totalGlobalMem']))
if a.method=='cuvs':config.update(cuvs_library=str(LIB),cuvs_library_sha256=filehash(LIB))
def cpu_scores(q,cells,ends):
 result=np.empty(int(ends[-1]),'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);size=int(counts[c]);residual=(q-np.r_[centers[0,c//1024],centers[1,c%1024]]).reshape(8,16);table=np.zeros((8,1<<bits),'f4')
  for d in range(16):delta=books[:,:,d]-residual[:,d,None];table+=delta*delta
  with open(paths[c%2],'rb') as f:f.seek(int(starts[c%2][c//2])*bits);code=np.fromfile(f,dtype='u1',count=size*bits).reshape(size,bits)
  score=np.zeros(size,'f4')
  for sub in range(8):
   bit=sub*bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   score+=table[sub,label&((1<<bits)-1)]
  result[ends[j]:ends[j+1]]=score
 return result

assert filehash(route_path)==membership['bindings']['routes_sha256']

assert a.bits==8 and a.method=="cuvs" and a.phase=="interface" and a.driver_reserve_mib==2 and a.rmm_limit_mib==6
import traceback
import cuvs_native_producer as cn
import rmm
assert not (D/'accounting.json').exists()
config['scope']='One unchanged2MiB driver/6MiB RMM accounting diagnostic, no performance result'
(D/'config.json').write_text(json.dumps(config,indent=2))
producer=ResidentProducer(bits,paths,books,counts,starts,centers,max_r=20000,reserve_bytes=2*1024**2,expected_file_sha=hashes)
diagnostic=dict(config=config,events=[],complete=False)
def record(label):
 producer.snap(label);row=dict(producer.ledger[-1]);mr=rmm.mr.get_current_device_resource()
 if hasattr(mr,'allocation_counts'):
  counters=mr.allocation_counts;row['rmm']={name:int(getattr(counters,name)) for name in ('current_bytes','peak_bytes','current_count','peak_count','total_bytes','total_count')}
 diagnostic['events'].append(row);diagnostic['ledger']=producer.ledger
 (D/'accounting.json').write_text(json.dumps(diagnostic,indent=2))
 print(json.dumps(row),flush=True)
class InstrumentedSelect(cn.Select):
 def __init__(self,x,k,stream):
  self.x=x;self.k=k;self.stream=stream;self.values=cp.empty(k,'f4');self.indices=cp.empty(k,'i8')
  record('pre_resource_create_after_output_allocation')
  self.resource=cn.ct.c_size_t();cn.check(cn.api.cuvsResourcesCreate(cn.ct.byref(self.resource)))
  record('post_resource_create')
  cn.check(cn.api.cuvsStreamSet(self.resource,stream.ptr));record('post_resource_stream_set')
  cn.check(cn.api.cuvsResourcesSetWorkspacePool(self.resource,0));record('post_resource_workspace_pool_zero')
  self.owner=[cn.dl(x),cn.dl(self.values),cn.dl(self.indices)]
cn.Select=InstrumentedSelect
serving=None
try:
 record('pre_serving_arena_constructor')
 serving=OrdinaryServing(producer,20000,'cuvs',6*1024**2)
 diagnostic['arena']=serving.memory();record('post_serving_arena_constructor')
 for qi in (1793,111):
  with open(B/'query.bin','rb') as f:f.seek(8+qi*128);q=np.fromfile(f,'u1',128).astype('f4')
  cells=frozen_routes['probes'][route_index[qi]].astype('i8').copy()
  diagnostic['active_query']=qi;record(f'pre_warm_q{qi}')
  serving.run(cells,q);producer.stream.synchronize();record(f'post_warm_q{qi}')
 diagnostic['complete']=True
except Exception as exc:
 diagnostic['failure']=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
 try:record('failure_state_before_cleanup')
 except Exception as secondary:diagnostic['snapshot_error']=repr(secondary)
 raise
finally:
 (D/'accounting.json').write_text(json.dumps(diagnostic,indent=2))
 if serving is not None:
  try:serving.close();record('after_resource_cleanup')
  except Exception as cleanup:diagnostic['cleanup_error']=repr(cleanup)
 diagnostic['source_unchanged']=sourcehash=={name:filehash(ROOT/name) for name in sourcehash}
 (D/'accounting.json').write_text(json.dumps(diagnostic,indent=2))
