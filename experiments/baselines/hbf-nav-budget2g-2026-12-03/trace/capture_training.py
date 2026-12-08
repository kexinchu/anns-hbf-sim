"""Trace-only original-query capture. Launch through guard_command.py remotely."""
import argparse,ctypes as ct,hashlib,json,os,socket,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--graph',required=True);p.add_argument('--pq',required=True);p.add_argument('--config',required=True);p.add_argument('--lib',required=True);p.add_argument('--runtime-gate',required=True);a=p.parse_args()
assert socket.gethostname().split('.')[0]=='cloudsys01' and os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1')
c=json.loads(Path(a.config).read_text());assert c['algo']=='MULTI_CTA' and c['width']>=1 and c['B']==128
assert c['K']>=c['R']>=10 and c['L']>=c['K'];assert c['graph_mib']%2==c['codes_mib']%2==0
qualification=json.loads(Path(c['quality_gate_path']).read_text());assert qualification['complete'] and qualification['eligible'] and all(x['recall']>=.965 for x in qualification['quality'])
for key in ('K','R','L','width','codes_mib','graph_mib','raw_mib'):assert qualification['config'][key]==c[key],key
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');out=Path(a.out);out.mkdir(exist_ok=False)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
gate=json.loads(Path(a.runtime_gate).read_text());assert gate['complete'] and gate['trace_library_sha256']==sha(Path(a.lib).with_name('libcuvs.so'))
import numpy as np,cupy as cp,rmm
from rmm.allocators.cupy import rmm_cupy_allocator
lib=ct.CDLL(a.lib);lib.nav_error.restype=ct.c_char_p
lib.nav_create.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int64,ct.c_int64];lib.nav_create.restype=ct.c_void_p
lib.nav_allocate.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_size_t];lib.nav_allocate.restype=ct.c_void_p
lib.nav_free.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_size_t]
lib.nav_search.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_size_t,ct.c_size_t,ct.c_int]
lib.nav_trace_init.argtypes=[ct.c_void_p,ct.c_size_t];lib.nav_trace_reset.argtypes=[ct.c_void_p,ct.c_uint32];lib.nav_trace_save.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_uint32,ct.POINTER(ct.c_uint64)]
lib.nav_stats.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64)]
cp.cuda.runtime.free(0);free,total=cp.cuda.runtime.memGetInfo();context=total-free
handle=lib.nav_create(a.graph.encode(),a.pq.encode(),c['graph_mib']//2,c['codes_mib']//2);assert handle,lib.nav_error()
def allocate(n,stream):
 ptr=lib.nav_allocate(handle,n,stream.__cuda_stream__()[1]);assert ptr or n==0,lib.nav_error();return ptr or 0
def freeptr(ptr,n,stream):assert lib.nav_free(handle,ptr,n,stream.__cuda_stream__()[1])==0
mr=rmm.mr.CallbackMemoryResource(allocate,freeptr);rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
capacity=(int(c.get('trace_mib',1024))<<20)//24;assert lib.nav_trace_init(handle,capacity)==0,lib.nav_error()
def header(path):
 with open(path,'rb') as f:return struct.unpack('<QQQ',f.read(24))
gh=header(Path(a.graph)/'graph.matrix');ch=header(Path(a.pq)/'codes.matrix');assert gh[0]==ch[0]==32000000
query=Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin');qh=np.memmap(query,dtype='<f4',mode='r',offset=8,shape=(10000,512))
assert sha(query)=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
q=cp.empty((128,512),'f4');ids=cp.empty((128,c['K']),'u4');dist=cp.empty((128,c['K']),'f4');files=[];terminal=[]
manifest=dict(complete=False,overflow=0,query_rows=[0,4096],trace_passes_per_query=1,config=c,parameters=c,files=files,terminal_files=terminal,split='training',runtime_gate_passed=True,runtime_gate_sha256=sha(a.runtime_gate),quality_gate_sha256=sha(c['quality_gate_path']),event_schema='le_u32_query_cta_round_type_node_reserved_24bytes')
try:
 for start in range(0,4096,128):
  host_query=np.array(qh[start:start+128],copy=True);q.set(host_query);cp.cuda.get_current_stream().synchronize()
  assert lib.nav_trace_reset(handle,start)==0,lib.nav_error()
  assert lib.nav_search(handle,q.data.ptr,ids.data.ptr,dist.data.ptr,128,c['K'],c['L'],c['width'],0)==0,lib.nav_error()
  counts=(ct.c_uint64*3)();path=out/f'events-{start}.bin'
  assert lib.nav_trace_save(handle,str(path).encode(),128,counts)==0,lib.nav_error()
  ii=ids.get();dd=dist.get();valid=ii<32000000;sent=ii==np.iinfo(np.uint32).max
  assert np.isfinite(dd).all() and np.all(valid|(sent&(dd==np.finfo(np.float32).max))) and np.all(valid.sum(axis=1)>=10)
  assert all(len(np.unique(row[row<32000000]))==len(row[row<32000000]) for row in ii)
  order=np.lexsort((ii,np.where(valid,dd,np.inf)),axis=1);chosen=np.take_along_axis(ii,order[:,:c['R']],axis=1)
  tpath=out/f'terminal-{start}.npy';np.save(tpath,chosen);np.savez(out/f'candidates-{start}.npz',ids=ii,distances=dd)
  vals=(ct.c_uint64*6)();assert lib.nav_stats(handle,vals)==0
  assert vals[0]<=1984<<20 and vals[1]<=16<<30 and vals[4]-context<=2<<30
  files.append(dict(path=str(path),sha256=sha(path),event_count=int(counts[0]),query_offset=0,payload_offset_bytes=0,graph_events=int(counts[1]),code_events=int(counts[2])))
  terminal.append(dict(path=str(tpath),sha256=sha(tpath),query_rows=[start,start+128],query_offset=start,query_count=128,same_trace_search=True,valid_counts=(chosen<32000000).sum(axis=1).tolist(),invalid_id=int(np.iinfo(np.uint32).max)))
  (out/'progress.json').write_text(json.dumps(dict(completed_queries=start+128,device_current=int(vals[0]),host_current=int(vals[1]),device_peak=int(vals[2])),indent=2))
 dm=json.loads((root/'dataset32m_manifest.json').read_text());assert dm['complete']
 manifest['identity']=dict(dataset_sha256=dm['base_sha256'],dataset_manifest_sha256=sha(root/'dataset32m_manifest.json'),query_sha256=sha(query),graph_sha256=sha(Path(a.graph)/'graph.matrix'),graph_manifest_sha256=sha(Path(a.graph)/'artifact_manifest.json'),pq_artifact_manifest_sha256=sha(Path(a.pq)/'artifact_manifest.json'),bridge_sha256=sha(a.lib),source_sha256=sha(__file__))
 # All 32M graph/code matrices are fixed-stride; PQ header is uint32 plus PQ bytes.
 pqbytes=64 if ch[1] in (68,80) else 128 if ch[1] in (132,144) else None
 assert pqbytes is not None,'unreviewed PQ storage stride'
 manifest['representations']={kind:dict(rows=int(h[0]),row_stride_bytes=int(h[1]*h[2]),row_access_bytes=access,logical_bytes=int(h[0]*h[1]*h[2]),grain_bytes=2097152,layout='row_major_fixed_stride',access_contract_verified=True) for kind,h,access in [('graph',gh,int(gh[1]*4)),('code',ch,4+pqbytes)]}
 manifest['event_count']=sum(x['event_count'] for x in files)
 (out/'terminal_manifest.json').write_text(json.dumps(dict(complete=True,query_rows=[0,4096],identity=manifest['identity'],parameters=c,same_trace_search=True,files=terminal,split='training',invalid_id=int(np.iinfo(np.uint32).max),candidate_contract='up_to_R_valid_with_exact_UINTMAX_FLTMAX_tail; at_least10; masked_tail_has_no_raw_demand'),indent=2))
 manifest.update(complete=True,limitations=['Instrumentation atomics can perturb shared visited-hash competition and traversal','CTA-local rounds are not global barriers; no HBF-ready timestamps or counterfactual HBF E2E','One-shot process retains mapped trace allocation until exit'])
except Exception as e:manifest['error']=repr(e);raise
finally:(out/'training_manifest.json').write_text(json.dumps(manifest,indent=2))
