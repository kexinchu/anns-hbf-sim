import socket,ctypes as C,json,time,gc,argparse
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20'
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--canonical',action='store_true');a=ap.parse_args()
cp.get_default_memory_pool().set_limit(size=30*1024**3)
layout=np.load(D/'producer/data/imi-layout.npz');counts=layout['counts'].astype('u4')
pad=((counts.astype('u8')+31)//32)*32;po=np.r_[np.uint64(0),np.cumsum(pad)[:-1]].astype('u8')
raw=cp.empty(8*1024**3,'u1');raw.fill(0)
packed=cp.zeros(int(pad.sum())*16,'u1');gpo=cp.asarray(po);gc=cp.asarray(counts)
pack=cp.RawKernel(r'''extern "C" __global__ void pack(const unsigned long long*src,const unsigned long long*offs,const unsigned*n,const unsigned long long*po,unsigned long long*out,int disk){int cell=blockIdx.x*2+disk;for(unsigned i=threadIdx.x;i<n[cell];i+=blockDim.x)out[(po[cell]+i)*2]=src[offs[cell/2]+i];}''','pack')
for disk in (0,1):
 src=np.memmap(D/f'producer/resident8/full_pq8x8_file{disk}.bin',mode='r',dtype='u8');gsrc=cp.asarray(src)
 starts=np.r_[np.uint64(0),np.cumsum(counts[disk::2],dtype='u8')[:-1]];go=cp.asarray(starts)
 pack((len(counts)//2,),(256,),(gsrc,go,gc,gpo,packed,disk));cp.cuda.Device().synchronize()
 del gsrc,go,src;cp.get_default_memory_pool().free_all_blocks();print('PACKED',disk,flush=True)
ptrs=packed.data.ptr+gpo*16
coarse=np.load(D/'producer/data/imi-centers.npz')['centers']
centers=cp.empty((len(counts),128),'f4');centers[:,:64]=cp.repeat(cp.asarray(coarse[0]),1024,axis=0);centers[:,64:]=cp.tile(cp.asarray(coarse[1]),(1024,1))
book=cp.asarray(np.load(D/'producer/resident6/pq8bit/centroids_canonical.npy').reshape(8,256,16).transpose(0,2,1).copy())
queries=np.load(D/'queries.npy').astype('f4');cells=np.load(D/'frozen_cells.npy');refs=np.load(D/'frozen_positions.npy');N=counts[cells].sum(axis=1)
lib=C.CDLL(str(P/'libnative_core.so'));V=C.c_void_p;I=C.c_int
lib.make_plan.argtypes=[I,I,V];lib.make_plan.restype=V;lib.run_plan.argtypes=[V]*11+[I];lib.run_plan.restype=I;lib.free_plan.argtypes=[V]
def groups(ids):
 order=ids[np.argsort(N[ids],kind='stable')];result=[];cur=[];bucket=None
 for qi in order:
  bb=int(N[qi]-1).bit_length()
  if cur and (bb!=bucket or len(cur)>=64 or (len(cur)+1)*int(N[qi])>32*1024**2):result.append(np.array(cur));cur=[]
  cur.append(int(qi));bucket=bb
 if cur:result.append(np.array(cur))
 return result
def one(ix):
 b=len(ix);n=int(N[ix].max());q=cp.asarray(queries[ix]);c=cp.asarray(cells[ix]);ends=cp.asarray(np.cumsum(counts[cells[ix]],axis=1,dtype='u4'));scores=cp.empty((b,n),'f4');v=cp.empty((b,20000),'f4');ids=cp.empty((b,20000),'i4')
 h=lib.make_plan(b,n,cp.cuda.get_current_stream().ptr);assert h
 t=np.zeros(3,'f4');times=[]
 for rep in range(4):
  begin=time.perf_counter_ns();code=lib.run_plan(h,centers.data.ptr,book.data.ptr,ptrs.data.ptr,c.data.ptr,ends.data.ptr,q.data.ptr,scores.data.ptr,v.data.ptr,ids.data.ptr,t.ctypes.data,2 if a.canonical else 1);assert code==0,code
  times.append(dict(adc_ms=float(t[0]),select_ms=float(t[1]),canonical_ms=float(t[2]),wall_ms=(time.perf_counter_ns()-begin)/1e6))
 out=cp.asnumpy(ids);agree=np.sum(np.sort(out,axis=1)==refs[ix],axis=1)
 # Set intersection distinguishes boundary swaps from output-order differences.
 overlaps=[len(np.intersect1d(row,refs[qi])) for row,qi in zip(out,ix)]
 np.save(P/f'native_positions_{ix[0]}_{len(ix)}.npy',out)
 free,total=cp.cuda.runtime.memGetInfo();assert total-free<32*1024**3
 result=dict(qids=ix.tolist(),times=times,exact_set_rows=int(np.sum(agree==20000)),candidate_intersection=overlaps,device_bytes=total-free)
 if a.canonical:assert result['exact_set_rows']==b,result
 lib.free_plan(h);return result
rows=[]
for B in ([64] if a.smoke else [64,128,256,512,1024,2048,4096]):
 for start in range(0,64 if a.smoke else 4096,B):
  rr=[one(ix) for ix in groups(np.arange(start,start+B))];rows.append(dict(B=B,start=start,groups=rr))
  (P/'native_progress.json').write_text(json.dumps(dict(rows=rows,complete=False)))
 print('B COMPLETE',B,flush=True)
(P/('native_smoke.json' if a.smoke else 'native_all.json')).write_text(json.dumps(dict(complete=True,rows=rows,raw_bytes=raw.nbytes,packed_bytes=packed.nbytes,scope='Official cuVS 26.02 compiled ADC and select_k with frozen MIQ routes; not public end-to-end search API. No Python between native ADC and selection. Cold/warm iterations retained. Candidate parity audited; no recall claim if candidate sets differ.'),indent=2))
print('NATIVE COMPLETE',flush=True)
