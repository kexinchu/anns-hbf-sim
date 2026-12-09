import socket,sys,ctypes as C,time,json,hashlib,gc
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20';sys.path.insert(0,str(D))
from page_engine import Engine,CAP,TOTALPAGES,PAGES0
cp.get_default_memory_pool().set_limit(size=31*1024**3)
layout=np.load(D/'producer/data/imi-layout.npz');counts=layout['counts'];cells=np.load(D/'frozen_cells.npy');positions=cp.asarray(np.load(D/'frozen_positions.npy'))
# Reserve the native interleaved index footprint during isolated grouping tests.
packed_bytes=int((((counts.astype('u8')+31)//32)*32).sum())*16
index_reserve=cp.empty(packed_bytes,'u1');index_reserve.fill(0)
e=Engine(positions,cells,counts,layout['offsets'])
src=(D/'page_engine.py').read_text().split(' def unit(self,start,B,dist_sep,dist_fused,ids):\n',1)[1].split('  del pair,pages',1)[0]
scope=dict(cp=cp,np=np,time=time,R=20000,CAP=CAP,PAGES0=PAGES0)
exec('def ref(self,start,B):\n'+src+'  return frags,unique,self.lru,nhit,group_ms,group_wall\n',scope);ref=scope['ref']
lib=C.CDLL(str(P/'libnative_group.so'));V=C.c_void_p;I=C.c_int
lib.group_create.argtypes=[I,I,I];lib.group_create.restype=V
lib.group_run.argtypes=[V]*8+[C.c_ulonglong]+[V]*3;lib.group_run.restype=I
lib.group_ptrs.argtypes=[V,V];lib.group_free.argtypes=[V]
def view(ptr,n,dtype,owner):
 mem=cp.cuda.UnownedMemory(ptr,n*np.dtype(dtype).itemsize,owner);return cp.ndarray((n,),dtype=dtype,memptr=cp.cuda.MemoryPointer(mem,0))
def digest(x):return hashlib.sha256(cp.asnumpy(x).tobytes()).hexdigest()
rows=[]
for B in [64,128,256,512,1024,2048,4096]:
 e.reset()
 for start in range(0,4096,B):
  cp.get_default_memory_pool().free_all_blocks();h=lib.group_create(B*20000,TOTALPAGES,CAP);assert h
  out=(V*3)();lib.group_ptrs(h,out);stat=np.zeros(4,'i4');ms=np.zeros(3,'f4');native=[]
  for rep in range(4):
   t=time.perf_counter_ns();ret=lib.group_run(h,e.positions[start:start+B].data.ptr,e.cells[start:start+B].data.ptr,e.ends[start:start+B].data.ptr,e.offsets.data.ptr,e.map.data.ptr,e.cachekeys.data.ptr,e.lru.data.ptr,PAGES0,e.s.ptr,stat.ctypes.data,ms.ctypes.data);assert ret==0,ret
   native.append(dict(address_ms=float(ms[0]),sort_unique_ms=float(ms[1]),lru_ms=float(ms[2]),gpu_ms=float(ms.sum()),wall_ms=(time.perf_counter_ns()-t)/1e6))
  nf=B*20000+int(stat[0]);nu=int(stat[1]);nh=int(stat[2]);assert int(stat[3])==CAP-nh
  keys=view(out[0],nf,'u8',h);uk=view(out[1],nu,'u8',h);lr=view(out[2],CAP,'u4',h)
  hashes=[digest(keys),digest((uk>>32)&0x7fffffff),digest(lr)]
  used_native=cp.cuda.runtime.memGetInfo();del keys,uk,lr;lib.group_free(h);cp.get_default_memory_pool().free_all_blocks()
  old_lru=e.lru.copy();reference=[]
  for rep in range(4):
   e.lru=old_lru.copy();f,u,l,hh,gg,ww=ref(e,start,B);reference.append(dict(gpu_ms=gg,wall_ms=ww))
   if rep==3:
    assert [digest(f),digest(u.astype('u8')),digest(l.astype('u4'))]==hashes,('group mismatch',B,start)
    assert hh==nh and len(u)==nu
   del f
  # Replay exact original page admission order to retain cache state across batches.
  clock=0
  for p0 in range(nh,nu,65536):
   pp=u[p0:p0+65536];e.k['admit'](((len(pp)+255)//256,),(256,),(pp,e.map,e.cachekeys,e.lru,CAP,clock,len(pp)));clock=(clock+len(pp))%CAP
  if clock:e.lru=cp.concatenate((e.lru[clock:],e.lru[:clock]))
  free,total=cp.cuda.runtime.memGetInfo();peak=max(total-free,used_native[1]-used_native[0]);assert peak<32*1024**3
  rows.append(dict(B=B,start=start,cold_pages=nu-nh,unique_pages=nu,native=native,reference=reference,device_bytes=peak,exact_keys_pages_lru=True));del u,l,old_lru
  (P/'group_progress.json').write_text(json.dumps(dict(rows=rows,complete=False)))
 print('GROUP B COMPLETE',B,flush=True)
(P/'group_all.json').write_text(json.dumps(dict(complete=True,rows=rows,raw_bytes=8*1024**3,index_footprint_reservation_bytes=packed_bytes,scope='Isolated matched grouping experiment with native-index footprint reservation; original candidate positions and LRU admission trace. No original vector distance computation in these timings.'),indent=2))
