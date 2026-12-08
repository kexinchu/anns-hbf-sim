import os,time,json,ctypes as C,sys,gc,hashlib
from pathlib import Path
import numpy as np,cupy as cp,faiss
sys.path.insert(0,'/home/kec23008/hbf-gpu-strong-kernels-2026-11-19')
from blas import lib,handle,alpha,beta,set_stream
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
cp.get_default_memory_pool().set_limit(size=32*1024**3)
lib.cublasSgemmBatched.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_int]
d=np.load('test2048.npz');q=d['queries'];gt=d['gt'];sizes=d['sizes'];offsets=d['offsets'];ids=d['ids']
x=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200)),copy=True)
# One shared packed index; offline packing excluded from service time, resident and refresh modes explicit.
pinned=cp.cuda.alloc_pinned_memory((10000000+512)*800);host=np.frombuffer(pinned,np.float32,count=(10000000+512)*200).reshape(-1,200);host[:10000000]=x[ids];host[10000000:]=0;del x
X=cp.asarray(host);ID=cp.asarray(ids);S=cp.asarray(sizes);O=cp.asarray(offsets);print('index ready',flush=True)
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);res.setDefaultNullStreamAllDevices();cfg=faiss.GpuIndexFlatConfig();cfg.device=0;coarse=faiss.GpuIndexFlatIP(res,200,cfg);coarse.add(d['centroids'])
mod=cp.RawModule(code=Path('kernels.cu').read_text(),options=('--std=c++17',));func={n:mod.get_function(n) for n in ['group','classify','prepare','select_scores','merge','fused8','fused16','fused32']}
rows=[];tuning=[];refs={}
def run(qh,method,refresh=False,answer=True):
 B=len(qh);marks=[];wall=time.perf_counter_ns()
 def mark(name):
  e=cp.cuda.Event();e.record();marks.append((name,e))
 mark('start')
 if refresh:X.set(host)
 Q=cp.asarray(qh);mark('input_transfer')
 routes=cp.empty((B,256),cp.int64);cd=cp.empty((B,256),cp.float32)
 coarse.search_c(B,faiss.cast_integer_to_float_ptr(Q.data.ptr),256,faiss.cast_integer_to_float_ptr(cd.data.ptr),faiss.cast_integer_to_idx_t_ptr(routes.data.ptr));mark('coarse_route')
 counts=cp.zeros(4096,cp.int32);pairs=cp.empty((4096,B),cp.int32);func['group'](((B*256+255)//256,),(256,),(routes,counts,pairs,B))
 tiles=(S+127)//128;pd=cp.empty(B*256+1,cp.int64);pd[0]=0;cp.cumsum(tiles[routes.ravel()],out=pd[1:]);qoff=pd[::256]*10
 # Scalar sizes return to host for allocation/launch only; all membership grouping remains GPU-side.
 total=int(pd[-1].get());chunks=(int(cp.max(cp.diff(qoff)).get())+1023)//1024
 vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64)
 cv=cp.empty((B,chunks,10),cp.float32);ci=cp.empty((B,chunks,10),cp.int64);fv=cp.empty((B,10),cp.float32);fi=cp.empty((B,10),cp.int64);mo=cp.arange(B+1,dtype=cp.int64)*(chunks*10)
 if method.startswith('fused'):
  bm=int(method[5:]);tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((counts+bm-1)//bm)*tiles,out=tasks[1:]);nt=int(tasks[-1].get());mark('gpu_group_prepare')
  func[method]((nt,),(256,),(X,Q,counts,pairs,S,O,ID,tasks,pd,vals,out,B));mark('gemm_local_top10')
  scorebytes=0
 else:
  bids=cp.empty(4096,cp.int32);slots=cp.empty(4096,cp.int32);bc=cp.zeros(480,cp.int32)
  func['classify']((16,),(256,),(counts,S,bids,slots,bc,4096));hc=bc.get();bi=np.arange(480);ms=1<<(bi//40);ns=(bi%40)*512
  bo=np.r_[0,np.cumsum(hc)].astype(np.int32);qo=np.r_[0,np.cumsum(hc*ms*200)].astype(np.int64);so=np.r_[0,np.cumsum(hc*ms*ns)].astype(np.int64)
  qg=cp.empty(int(qo[-1]),cp.float32);scores=cp.empty(int(so[-1]),cp.float32);xp=cp.empty(4096,cp.uint64);qp=cp.empty_like(xp);sp=cp.empty_like(xp);gl=cp.empty(4096,cp.int32);dbo=cp.asarray(bo);dqo=cp.asarray(qo);dso=cp.asarray(so)
  func['prepare']((4096,),(256,),(Q,X,counts,pairs,bids,slots,O,dqo,dso,dbo,qg,scores,xp,qp,sp,gl,B));mark('gpu_group_prepare');set_stream()
  for b in np.flatnonzero(hc):
   m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);p=int(bo[b]);s=int(so[b]);status=lib.cublasSgemmBatched(handle,1,0,n,m,200,C.byref(alpha),C.c_void_p(xp.data.ptr+p*8),200,C.c_void_p(qp.data.ptr+p*8),200,C.byref(beta),C.c_void_p(sp.data.ptr+p*8),n,g)
   if status:raise RuntimeError(status)
   func['select_scores']((g,m,(n+127)//128),(32,),(scores[s:],gl[p:],counts,pairs,S,O,ID,pd,vals,out,B,m,n))
  mark('gemm_local_top10');padded_pairs=int(so[-1]);scorebytes=int(scores.nbytes)
 func['merge']((B,chunks),(256,),(vals,out,qoff,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10));mark('global_merge')
 ans=cp.asnumpy(fi);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 useful=int(cp.sum(S[routes]).get())*400
 if method.startswith('fused'):padded_pairs=int((cp.sum(((counts+bm-1)//bm)*bm*tiles)*128).get())
 return ans,dict(wall_ms=elapsed,stages_ms=times,useful_flops=useful,padded_flops=padded_pairs*400,score_bytes=scorebytes,live_pool_bytes=cp.get_default_memory_pool().used_bytes(),device_free_bytes=cp.cuda.runtime.memGetInfo()[0],grouping='GPU atomics and prefix sums; scalar/bucket counts copied for launch/allocation, charged',scope='CPU queries to CPU top10 IDs, GPU-resident index' if not refresh else 'CPU queries plus full packed host index refresh to CPU top10 IDs; index packing offline')
# Warm compilation and choose among ordinary FP32 SIMT GEMM tile shapes, then freeze per batch size.
for B in (128,1024,2048):
 scores={}
 for method in ['fused8','fused16','fused32','cublas']:
  ans,r=run(q[:B],method);rec=np.mean([len(set(a)&set(b))/10 for a,b in zip(ans,gt[:B])]);print('warm',B,method,rec,r['wall_ms'],flush=True)
  if method=='fused8':ref=ans.copy()
  assert all(set(a)==set(b) for a,b in zip(ans,ref)),('top10 mismatch',B,method)
  times=[]
  for rep in range(2):_,r=run(q[:B],method);times.append(r['wall_ms'])
  scores[method]=float(np.mean(times));tuning.append(dict(batch=B,method=method,wall_ms=times,recall=float(rec)))
 best=min(['fused8','fused16','fused32'],key=scores.get);print('chosen',B,best,scores,flush=True)
 # Rotate both implementations; retain all per-query answers and raw repetitions.
 for refresh in (False,True):
  for rep in range(3):
   methods=[best,'cublas'] if rep%2==0 else ['cublas',best]
   for lo in range(0,len(q),B):
    for method in methods:
     ans,r=run(q[lo:lo+B],method,refresh);rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+B])]);key=(B,lo)
     if key not in refs:refs[key]=ans.copy()
     agree=float(np.mean([set(a)==set(b) for a,b in zip(ans,refs[key])]))
     assert agree==1. and rec.mean()>=.95
     r.update(batch=B,lo=lo,method=method,refresh=refresh,repeat=rep,recall=float(rec.mean()),good_fraction=float(np.mean(rec>=.9)),set_agreement=agree)
     rows.append(r);np.save(f'answers_b{B}_{lo}_{method}.npy',ans)
  Path('results.json').write_text(json.dumps(dict(rows=rows,tuning=tuning,source_sha256=hashlib.sha256(Path('kernels.cu').read_bytes()).hexdigest(),memory_budget_GiB=32,precision='FP32 FMA; TF32 disabled; unchanged IVF4096 lists/nprobe256'),indent=2));print('done',B,refresh,flush=True)
print('COMPLETE',flush=True)
