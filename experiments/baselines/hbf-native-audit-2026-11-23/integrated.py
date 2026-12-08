import socket,sys,time,json,ctypes as C,importlib.util,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20'
sys.argv.append('--library');sys.path.insert(0,str(P));sys.path.insert(0,str(D))
import compiled_bench as prod
import numpy as np,cupy as cp
from page_engine import Engine,CAP,TOTALPAGES,PAGES0
del prod.raw;cp.get_default_memory_pool().free_all_blocks()
prod.ALL_POS=cp.empty(prod.refs.shape,'i4');prod.PAYLOAD_RANK=np.empty_like(prod.refs)
engine=Engine(prod.ALL_POS,prod.cells,prod.counts,prod.layout['offsets'])
class RankView:
 def __init__(self,base):self.base=base
 def __getitem__(self,key):
  if isinstance(key,tuple):q,r=key;return self.base[q,prod.PAYLOAD_RANK[q,r]]
  return self.base[key,prod.PAYLOAD_RANK[key]]
engine.x=RankView(engine.x);engine.ids=RankView(engine.ids)
lib=C.CDLL(str(P/'libnative_group.so'));V=C.c_void_p;I=C.c_int
lib.group_create.argtypes=[I,I,I];lib.group_create.restype=V;lib.group_run.argtypes=[V]*8+[C.c_ulonglong]+[V]*3;lib.group_run.restype=I;lib.group_ptrs.argtypes=[V,V];lib.group_free.argtypes=[V]
def view(ptr,n,dtype,owner):return cp.ndarray((n,),dtype=dtype,memptr=cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr,n*np.dtype(dtype).itemsize,owner),0))
def head(self,start,B):
 wall=time.perf_counter_ns();a=self.event();stat=np.zeros(4,'i4');ms=np.zeros(3,'f4');h=self.group_handle
 ret=lib.group_run(h,self.positions[start:start+B].data.ptr,self.cells[start:start+B].data.ptr,self.ends[start:start+B].data.ptr,self.offsets.data.ptr,self.map.data.ptr,self.cachekeys.data.ptr,self.lru.data.ptr,PAGES0,self.s.ptr,stat.ctypes.data,ms.ctypes.data);assert ret==0
 cross,nu,nh,nt=map(int,stat);assert nt==CAP-nh
 ptr=(V*3)();lib.group_ptrs(h,ptr);frags=view(ptr[0],B*20000+cross,'u8',h);uk=view(ptr[1],nu,'u8',h);unique=((uk>>32)&0x7fffffff).astype('u4');self.lru=view(ptr[2],CAP,'i4',h).copy()
 # Complete consumer metadata, including address output and fragment boundaries.
 addr=cp.empty(B*20000,'u8');self.k['addresses'](((20000+255)//256,B),(256,),(self.positions[start:start+B],self.cells[start:start+B],self.ends[start:start+B],self.offsets,addr,B,20000,PAGES0))
 page=frags>>32;starts=cp.flatnonzero(cp.concatenate((cp.array([True]),page[1:]!=page[:-1])))
 cuts=np.array(sorted(set(list(range(0,nh,65536))+list(range(nh,nu,65536))+[0,nh,nu])),dtype='i8');ext=cp.concatenate((starts,cp.array([len(frags)],dtype=starts.dtype)));fragment_cuts=cp.asnumpy(ext[cp.asarray(cuts)])
 b=self.event();b.synchronize();self.last_native_group_ms=ms.tolist()
 return addr,frags,unique,nh,nu,cuts,fragment_cuts,self.ms(a,b),(time.perf_counter_ns()-wall)/1e6
source=(D/'page_engine.py').read_text().split('  q=self.q[start:start+B];clock=0;chunks=[];reconstruction_ms=0.\n',1)[1].split(' def batch(',1)[0]
scope=dict(cp=cp,np=np,time=time,R=20000,CAP=CAP,PAGES0=PAGES0,head=head)
exec('def unit(self,start,B,dist_sep,dist_fused,ids):\n  addr,frags,unique,nhit,npages,cuts,fragment_cuts,group_ms,group_wall=head(self,start,B)\n  q=self.q[start:start+B];clock=0;chunks=[];reconstruction_ms=0.\n'+source,scope)
Engine.unit=scope['unit']
# Exact native single-query MIQ route retained, including its measured CPU cost.
sys.path.insert(0,str(D/'faiss115'));import faiss
faiss.SIMDConfig.set_level(faiss.SIMDLevel_AVX2);faiss.omp_set_num_threads(1)
router=faiss.MultiIndexQuantizer(128,2,10);coarse=np.load(D/'producer/data/imi-centers.npz')['centers'];faiss.copy_array_to_vector(coarse.ravel(),router.pq.centroids);router.is_trained=True;router.ntotal=1<<20
route=C.CDLL(str(D/'libroute.so'));route.route_native.argtypes=[C.c_char_p]+[V]*4+[I]*3;route.route_native.restype=I
def produce(start,B):
 t=time.perf_counter_ns();q=prod.queries[start:start+B];dd=np.empty((B,317),'f4');labels=np.empty((B,317),'i8');assert route.route_native(str(D/'faiss115/faiss/libfaiss.so').encode(),int(router.this),q.ctypes.data,dd.ctypes.data,labels.ctypes.data,B,317,32)==0
 route_ms=(time.perf_counter_ns()-t)/1e6;assert np.array_equal((((labels&1023)<<10)+(labels>>10)).astype('u4'),prod.cells[start:start+B])
 t=time.perf_counter_ns();gg=prod.groups(np.arange(start,start+B));metadata_ms=(time.perf_counter_ns()-t)/1e6;out=[]
 for ix in gg:
  r=prod.one(ix,repetitions=1);t=r['times'][0];out.append(dict(qids=r['qids'],prepare_ms=r['prepare_ms'],gpu_ms=t['gpu_ms']+r['post_ms'],wall_ms=t['wall_ms']+r['post_ms'],setup_ms=t['lut_ms'],adc_ms=t['adc_ms'],cuvs_ms=t['select_ms'],stable_ties_ms=t['ties_ms']+r['post_ms']))
 return dict(route_ms=route_ms,metadata_ms=metadata_ms,groups=out)
out=P/'integrated';out.mkdir(exist_ok=False);rows=[]
engine.group_handle=lib.group_create(64*20000,TOTALPAGES,CAP);produce(0,64);engine.answer_tag='cpp_warm_';engine.batch(0,64,'page');lib.group_free(engine.group_handle)
for rep in (0,1):
 for B in ([64,128,256,512,1024,2048,4096] if rep==0 else [4096,2048,1024,512,256,128,64]):
  cp.get_default_memory_pool().free_all_blocks();engine.group_handle=lib.group_create(B*20000,TOTALPAGES,CAP);assert engine.group_handle;engine.reset();engine.answer_tag=f'cpp_r{rep}_'
  for start in range(0,4096,B):
   t=time.perf_counter_ns();pr=produce(start,B);rr=engine.batch(start,B,'page');row=dict(rep=rep,**rr,producer=pr,replay_wall_ms=(time.perf_counter_ns()-t)/1e6,native_group_stage_ms=engine.last_native_group_ms)
   name=f'r{rep}_page_B{B}_{start}.json';(out/name).write_text(json.dumps(row));rows.append(name);(out/'progress.json').write_text(json.dumps(dict(rows=len(rows),last=name)))
  assert bool(cp.all(engine.map[engine.cachekeys]==cp.arange(CAP,dtype='i4')).get());lib.group_free(engine.group_handle);print('INTEGRATED',rep,B,flush=True)
(out/'manifest.json').write_text(json.dumps(dict(complete=True,rows=rows,scope='Measured whole-chain components with real producer, fixed candidates and rerank; HBF payload reconstruction is offline, not physical HBF endpoint.')))
(out/'source_hashes.json').write_text(json.dumps({x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.glob('*.py')},indent=2));print('INTEGRATED COMPLETE',flush=True)
