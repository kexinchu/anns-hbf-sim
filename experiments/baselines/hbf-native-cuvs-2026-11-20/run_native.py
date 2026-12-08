import os,time,json,ctypes as C,gc
from pathlib import Path
import numpy as np,cupy as cp,cuvs
P=Path('/home/kec23008/hbf-native-cuvs-2026-11-20')
d=np.load('/home/kec23008/hbf-cutlass-2026-11-19/test2048.npz')
q=np.ascontiguousarray(d['queries']);gt=d['gt'];sizes=d['sizes'];offsets=d['offsets'];ids=d['ids'];cent=np.ascontiguousarray(d['centroids'])
ref=np.load('/home/kec23008/hbf-gemm-layout-2026-11-20/baseline_answers.npy')
x=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200))
cp.get_default_memory_pool().set_limit(size=512*1024**2)
lib=C.CDLL(str(P/'libnative.so'));lib.create.argtypes=[C.c_void_p,C.c_void_p];lib.create.restype=C.c_void_p
lib.add_list.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p];lib.audit_list.argtypes=lib.add_list.argtypes
lib.finish.argtypes=[C.c_void_p];lib.search.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
lib.memory_current.restype=C.c_uint64;lib.memory_peak.restype=C.c_uint64
st=cp.cuda.get_current_stream();ctx=lib.create(cent.ctypes.data,st.ptr);assert ctx
for l in range(4096):
 n=int(sizes[l]);lo=int(offsets[l]);ii=np.ascontiguousarray(ids[lo:lo+n],dtype=np.int64)
 xx=cp.asarray(np.ascontiguousarray(x[ii]));assert lib.add_list(ctx,l,n,xx.data.ptr,ii.ctypes.data)==0
 yy=cp.empty_like(xx);jj=np.empty_like(ii);assert lib.audit_list(ctx,l,n,yy.data.ptr,jj.ctypes.data)==0
 assert bool(cp.array_equal(xx,yy)) and np.array_equal(ii,jj),l
 if l%512==0:print('imported/audited',l,flush=True)
 del xx,yy
assert lib.finish(ctx)==0;st.synchronize();cp.get_default_memory_pool().free_all_blocks()
P.joinpath('index_audit.json').write_text(json.dumps(dict(cuvs=cuvs.__version__,lists=4096,vectors=int(sizes.sum()),all_list_vectors_bitwise_equal=True,all_list_ids_equal=True,centers='copied without training',rmm_live=lib.memory_current(),rmm_peak_build=lib.memory_peak()),indent=2))
print('INDEX_READY',lib.memory_current(),flush=True)
rows=[]
reps=2 if os.environ.get('PROFILE') else 15
for rep in range(reps):
 if os.environ.get('PROFILE') and rep==1:
  rt=C.CDLL('/home/kec23008/miniconda3/envs/gpu-anns/lib/libcudart.so.12');assert rt.cudaProfilerStart()==0
 st.synchronize();t=time.perf_counter_ns();start=cp.cuda.Event();mid=cp.cuda.Event();end=cp.cuda.Event();start.record()
 dq=cp.asarray(q);di=cp.empty((2048,10),cp.int64);ds=cp.empty((2048,10),cp.float32);mid.record()
 assert lib.search(ctx,dq.data.ptr,2048,256,di.data.ptr,ds.data.ptr)==0;end.record()
 out=cp.asnumpy(di);st.synchronize();wall=(time.perf_counter_ns()-t)/1e6
 if os.environ.get('PROFILE') and rep==1:assert rt.cudaProfilerStop()==0
 recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(out,gt)]));agreement=float(np.mean([set(a)==set(b) for a,b in zip(out,ref)]))
 r=dict(rep=rep,wall_ms=wall,search_ms=cp.cuda.get_elapsed_time(mid,end),h2d_ms=cp.cuda.get_elapsed_time(start,mid),recall=recall,set_agreement=agreement,rmm_live=lib.memory_current(),rmm_peak=lib.memory_peak(),cupy_reserved=cp.get_default_memory_pool().total_bytes(),device_free=cp.cuda.runtime.memGetInfo()[0])
 assert r['rmm_peak']+r['cupy_reserved']<32*1024**3
 rows.append(r);print(json.dumps(r),flush=True);P.joinpath('native_results_profile.json' if os.environ.get('PROFILE') else 'native_results.json').write_text(json.dumps(rows,indent=2));np.save(P/('native_answers_profile.npy' if os.environ.get('PROFILE') else 'native_answers.npy'),out)
print('COMPLETE',flush=True)
