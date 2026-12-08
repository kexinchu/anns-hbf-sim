import socket,ctypes as C,json,time,argparse,sys
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20'
cp.get_default_memory_pool().set_limit(size=29*1024**3)
layout=np.load(D/'producer/data/imi-layout.npz');counts=layout['counts'];cells=np.load(D/'frozen_cells.npy');refs=np.load(D/'frozen_positions.npy');queries=np.load(D/'queries.npy').astype('f4');N=counts[cells].sum(axis=1)
raw=cp.empty(8*1024**3,'u1');raw.fill(0)
codes=[cp.asarray(np.memmap(D/f'producer/resident8/full_pq8x8_file{d}.bin',mode='r',dtype='u8')) for d in (0,1)]
meta=np.empty((len(counts),2),'u4');meta[:,0]=counts
for d in (0,1):meta[d::2,1]=np.r_[0,np.cumsum(counts[d::2])][:-1]
gm=cp.asarray(meta);coarse=cp.asarray(np.load(D/'producer/data/imi-centers.npz')['centers']);book=cp.asarray(np.load(D/'producer/resident6/pq8bit/centroids_canonical.npy'))
lib=C.CDLL(str(P/'libcompiled_core.so'));V=C.c_void_p;I=C.c_int
lib.custom_create.argtypes=[V];lib.custom_create.restype=V;lib.custom_run.argtypes=[V]*11+[I]*3+[V]*2;lib.custom_run.restype=I
h=lib.custom_create(cp.cuda.get_current_stream().ptr);assert h
# Reusable serving workspace, independent of query-specific group shape.
scores=cp.empty(32*1024**2,'f4');v=cp.empty((64,20000),'f4');ids=cp.empty((64,20000),'i4');q=cp.empty((64,128),'f4');c=cp.empty((64,317),'u4')
def groups(ix):
 order=ix[np.argsort(N[ix],kind='stable')];out=[];cur=[];bb=None
 for qi in order:
  key=int(N[qi]-1).bit_length()
  if cur and (key!=bb or len(cur)>=64 or (len(cur)+1)*int(N[qi])>32*1024**2):out.append(np.array(cur));cur=[]
  cur.append(int(qi));bb=key
 if cur:out.append(np.array(cur))
 return out
def one(ix,repetitions=4):
 b=len(ix);n=int(N[ix].max());nb=int(((counts[cells[ix]]+4095)//4096).sum(axis=1).max())
 before=time.perf_counter_ns();q[:b].set(queries[ix]);c[:b].set(cells[ix]);cp.cuda.get_current_stream().synchronize();prepare=(time.perf_counter_ns()-before)/1e6
 ms=np.zeros(4,'f4');tc=np.zeros(b,'i4');times=[]
 for rep in range(repetitions):
  start=time.perf_counter_ns();ret=lib.custom_run(h,codes[0].data.ptr,codes[1].data.ptr,c.data.ptr,gm.data.ptr,q.data.ptr,coarse.data.ptr,book.data.ptr,scores.data.ptr,v.data.ptr,ids.data.ptr,b,n,nb,ms.ctypes.data,tc.ctypes.data);assert ret==0 and int(tc.max())<=65536,(ret,tc)
  times.append(dict(lut_ms=float(ms[0]),adc_ms=float(ms[1]),select_ms=float(ms[2]),ties_ms=float(ms[3]),gpu_ms=float(ms.sum()),wall_ms=(time.perf_counter_ns()-start)/1e6))
 out=cp.asnumpy(ids[:b]);assert np.array_equal(np.sort(out,axis=1),refs[ix]),('candidate set mismatch',ix)
 if 'ALL_POS' in globals():
  aa=cp.cuda.Event();bb=cp.cuda.Event();aa.record();ALL_POS[cp.asarray(ix)]=ids[:b];bb.record();bb.synchronize();post_ms=float(cp.cuda.get_elapsed_time(aa,bb))
  for j,qi in enumerate(ix):PAYLOAD_RANK[qi]=np.searchsorted(refs[qi],out[j])
 else:post_ms=0.
 free,total=cp.cuda.runtime.memGetInfo();assert total-free<32*1024**3
 return dict(qids=ix.tolist(),prepare_ms=prepare,post_ms=post_ms,times=times,device_bytes=total-free,exact_candidate_sets=True,max_threshold_ties=int(tc.max()))
rows=[]
for B in ([] if '--library' in sys.argv else [64,128,256,512,1024,2048,4096]):
 for start in range(0,4096,B):
  rr=[one(ix) for ix in groups(np.arange(start,start+B))];rows.append(dict(B=B,start=start,groups=rr));(P/'compiled_progress.json').write_text(json.dumps(dict(rows=rows,complete=False)))
 print('COMPILED B COMPLETE',B,flush=True)
if '--library' not in sys.argv:(P/'compiled_all.json').write_text(json.dumps(dict(complete=True,rows=rows,raw_bytes=raw.nbytes,code_bytes=sum(x.nbytes for x in codes),scope='Original scalar FP32 LUT and shared-LUT ADC, compiled sm86 --fmad=false; official cuVS select; CUB boundary tie sort; single C++ call with no Python inside hot phases. Reusable workspace, input upload preparation measured separately. Every candidate set equals the frozen reference.'),indent=2))
