import os,time,json,ctypes as C,sys,gc,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for k,s in [('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg-cache')]:
 os.environ[k]=str(ROOT/s);(ROOT/s).mkdir(exist_ok=True)
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import numpy as np,cupy as cp,faiss
sys.path.insert(0,'/home/kec23008/hbf-gpu-strong-kernels-2026-11-19')
sys.path.insert(0,str(ROOT.parent))
from blas import lib,handle,alpha,beta,set_stream
from grouped_blas import GroupedBlas, _library
from list_kernels import LIST_SRC
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--profile',default='');ap.add_argument('--reps',type=int,default=2);args=ap.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
cp.get_default_memory_pool().set_limit(size=32*1024**3)
lib.cublasSetMathMode.argtypes=[C.c_void_p,C.c_int];assert lib.cublasSetMathMode(handle,2)==0
lib.cublasSgemmBatched.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_int]
d=np.load('/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz');q=d['queries'];gt=d['gt'];sizes=d['sizes'];offsets=d['offsets'];ids=d['ids']
validation=np.load('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs/validation_queries.npz')['queries'];assert len(validation)>=1024
base=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200))
X=cp.empty((10000000+512,200),cp.float32)
for start in range(0,len(ids),100000):X[start:start+100000].set(np.ascontiguousarray(base[ids[start:start+100000]]))
X[len(ids):]=0;ID=cp.asarray(ids);S=cp.asarray(sizes);O=cp.asarray(offsets)
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);res.setDefaultNullStreamAllDevices();cfg=faiss.GpuIndexFlatConfig();cfg.device=0;coarse=faiss.GpuIndexFlatIP(res,200,cfg);coarse.add(d['centroids'])
mod=cp.RawModule(code=(ROOT/'kernels.cu').read_text()+(ROOT/'extra.cu').read_text(),options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'));names=['group','classify','prepare','select_scores','merge','fused8','fused16','fused32','make_scan_tasks','scan128','pack_exact','select_exact','select_scores1024','select_exact1024'];func={n:mod.get_function(n) for n in names}
lmod=cp.RawModule(code=LIST_SRC,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'));scan1024=lmod.get_function('scan_tiles')
gblas=GroupedBlas(cp.cuda.Stream.null)
rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'));record_external=rt.cudaEventRecordWithFlags;record_external.argtypes=[C.c_void_p,C.c_void_p,C.c_uint];record_external.restype=C.c_int
print('READY',gblas.info,flush=True)
rows=[];tuning=[];refs={};route_refs={}
def save():
 (ROOT/'results_fast.json').write_text(json.dumps(dict(rows=rows,tuning=tuning,precision='FP32 only; TF32 off; cuBLAS pedantic',memory_budget_GiB=32,blas_info=gblas.info,scope='GPU-resident 10M packed index. Supply-removal upper bound only, not HBF hardware measurement.',graph_scope='Pre-grouped graph includes scan, local top10 and global merge, device scheduling/gaps. Setup, routes, metadata, packing excluded; not kernel-only.',sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run_fast.py',ROOT/'kernels.cu',ROOT/'extra.cu',ROOT.parent/'grouped_blas.py']},query_sha256=hashlib.sha256(q.tobytes()).hexdigest()),indent=2))
def run(qh,method,graph=False):
 cp.cuda.runtime.deviceSynchronize();B=len(qh);variant=method;wide=method.endswith('_1024');method=method.removesuffix('_1024');marks=[];hostmarks=[];wall=time.perf_counter_ns()
 def mark(name):
  e=cp.cuda.Event();e.record();marks.append((name,e));hostmarks.append((name,(time.perf_counter_ns()-wall)/1e6))
 mark('start');Q=cp.asarray(qh);mark('input_transfer')
 routes=cp.empty((B,256),cp.int64);cd=cp.empty((B,256),cp.float32)
 coarse.search_c(B,faiss.cast_integer_to_float_ptr(Q.data.ptr),256,faiss.cast_integer_to_float_ptr(cd.data.ptr),faiss.cast_integer_to_idx_t_ptr(routes.data.ptr));mark('coarse_route')
 counts=cp.zeros(4096,cp.int32);pairs=cp.empty((4096,B),cp.int32);func['group'](((B*256+255)//256,),(256,),(routes,counts,pairs,B))
 tile=1024 if method=='scan1024' or wide else 128
 tiles=(S+tile-1)//tile;pd=cp.empty(B*256+1,cp.int64);pd[0]=0;cp.cumsum(tiles[routes.ravel()],out=pd[1:]);qoff=pd[::256]*10
 total=int(pd[-1].get());chunks=(int(cp.max(cp.diff(qoff)).get())+1023)//1024
 vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);cv=cp.empty((B,chunks,10),cp.float32);ci=cp.empty((B,chunks,10),cp.int64);fv=cp.empty((B,10),cp.float32);fi=cp.empty((B,10),cp.int64);mo=cp.arange(B+1,dtype=cp.int64)*(chunks*10)
 scorebytes=0;meta={};Kexec=200
 if method.startswith('scan'):
  dt=cp.empty((total,4),cp.int64);func['make_scan_tasks'](((total+255)//256,),(256,),(routes,pd,S,O,dt,B*256,tile));mark('gpu_group_prepare')
  def core():
   (scan1024 if tile==1024 else func['scan128'])((total,),(256,),(X,ID,Q,dt,vals,out))
 elif method.startswith('fused'):
  bm=int(method[5:]);tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((counts+bm-1)//bm)*tiles,out=tasks[1:]);nt=int(tasks[-1].get());Kexec=208;mark('gpu_group_prepare')
  def core():func[method]((nt,),(256,),(X,Q,counts,pairs,S,O,ID,tasks,pd,vals,out,B))
 elif method in ('grouped','exactbucketed','grouped_fast'):
  hc=counts.get();qo=np.r_[0,np.cumsum(hc,dtype=np.int64)];so=np.r_[0,np.cumsum(hc*sizes,dtype=np.int64)]
  qg=cp.empty((int(qo[-1]),200),cp.float32);scores=cp.empty(int(so[-1]),cp.float32);dqo=cp.asarray(qo);dso=cp.asarray(so)
  tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(counts*tiles,out=tasks[1:]);nt=int(tasks[-1].get());problems=[]
  tmeta=time.perf_counter_ns();active=np.flatnonzero(hc);g=len(active)
  assert np.all(sizes[active]>0) and np.all(hc[active]>0) and np.all(offsets[active]+sizes[active]<=len(ids))
  assert int(so[-1])*4==scores.nbytes and int(qo[-1])*800==qg.nbytes
  arrays={'ta':np.ones(g,np.int32),'tb':np.zeros(g,np.int32),'m':sizes[active].astype(np.int32),'n':hc[active].astype(np.int32),'k':np.full(g,200,np.int32),'lda':np.full(g,200,np.int32),'ldb':np.full(g,200,np.int32),'ldc':sizes[active].astype(np.int32),'size':np.ones(g,np.int32),'alpha':np.ones(g,np.float32),'beta':np.zeros(g,np.float32)}
  pointers=np.stack([X.data.ptr+offsets[active].astype(np.uint64)*800,qg.data.ptr+qo[active].astype(np.uint64)*800,scores.data.ptr+so[active].astype(np.uint64)*4]).astype(np.uint64)
  hostmeta=time.perf_counter_ns()-tmeta;tmeta=time.perf_counter_ns();dp=cp.asarray(pointers);cp.cuda.Stream.null.synchronize();devmeta=time.perf_counter_ns()-tmeta
  h=lambda name:C.c_void_p(arrays[name].ctypes.data)
  ga=(gblas.handle,h('ta'),h('tb'),h('m'),h('n'),h('k'),h('alpha'),C.c_void_p(dp.data.ptr),h('lda'),C.c_void_p(dp.data.ptr+g*8),h('ldb'),h('beta'),C.c_void_p(dp.data.ptr+g*16),h('ldc'),g,h('size'))
  meta=dict(host_metadata_wall_ns=hostmeta,device_metadata_wall_ns=devmeta,problem_count=g,shape_group_count=g,host_shape_array_bytes=sum(v.nbytes for v in arrays.values()),host_pointer_bytes=pointers.nbytes,device_pointer_bytes=dp.nbytes,scope='Vectorized metadata. Each active list is one group,size1. Bounds verified; independent CuPy-owned X/qg/scores allocations prevent alias. No perproblem CuPy views or quadratic validation.')
  scorebytes=int(scores.nbytes);func['pack_exact']((4096,),(256,),(Q,counts,pairs,dqo,qg,B));mark('gpu_group_prepare')
  def core():
   status=gblas.lib.cublasSgemmGroupedBatched(*ga)
   if status:raise RuntimeError(('grouped_fast',status))
   func['select_exact1024' if wide else 'select_exact']((nt,),(256 if wide else 32,),(scores,dso,counts,pairs,S,O,ID,tasks,pd,vals,out,B))

 else:
  bids=cp.empty(4096,cp.int32);slots=cp.empty(4096,cp.int32);bc=cp.zeros(480,cp.int32)
  func['classify']((16,),(256,),(counts,S,bids,slots,bc,4096));hc=bc.get();bi=np.arange(480);ms=1<<(bi//40);ns=(bi%40)*512
  bo=np.r_[0,np.cumsum(hc)].astype(np.int32);qo=np.r_[0,np.cumsum(hc*ms*200)].astype(np.int64);so=np.r_[0,np.cumsum(hc*ms*ns)].astype(np.int64)
  qg=cp.empty(int(qo[-1]),cp.float32);scores=cp.empty(int(so[-1]),cp.float32);xp=cp.empty(4096,cp.uint64);qp=cp.empty_like(xp);sp=cp.empty_like(xp);gl=cp.empty(4096,cp.int32);dbo=cp.asarray(bo);dqo=cp.asarray(qo);dso=cp.asarray(so)
  func['prepare']((4096,),(256,),(Q,X,counts,pairs,bids,slots,O,dqo,dso,dbo,qg,scores,xp,qp,sp,gl,B));mark('gpu_group_prepare');scorebytes=int(scores.nbytes)
  def core():
   set_stream()
   for b in np.flatnonzero(hc):
    m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);p=int(bo[b]);s=int(so[b]);status=lib.cublasSgemmBatched(handle,1,0,n,m,200,C.byref(alpha),C.c_void_p(xp.data.ptr+p*8),200,C.c_void_p(qp.data.ptr+p*8),200,C.byref(beta),C.c_void_p(sp.data.ptr+p*8),n,g)
    if status:raise RuntimeError(status)
    func['select_scores1024' if wide else 'select_scores']((g,m,(n+tile-1)//tile),(256 if wide else 32,),(scores[s:],gl[p:],counts,pairs,S,O,ID,pd,vals,out,B,m,n))
 def merge():
  func['merge']((B,chunks),(256,),(vals,out,qoff,cv,ci,chunks,1024));func['merge']((B,1),(256,),(cv,ci,mo,fv,fi,1,chunks*10))
 core();mark('scan_local_top10');merge();mark('global_merge');ans=cp.asnumpy(fi);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 live=cp.get_default_memory_pool().used_bytes();free,capacity=cp.cuda.runtime.memGetInfo();assert live+256*1024**2<32*1024**3
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 hr=cp.asnumpy(routes);hcount=np.bincount(hr.ravel(),minlength=4096);useful_pairs=int(np.sum(sizes[hr]));union_rows=int(np.sum(sizes[hcount>0]));Mpad=1;Npad=1
 if method.startswith('fused'):executed_pairs=int(np.sum(((hcount+bm-1)//bm)*bm*((sizes+127)//128)*128))
 elif method=='bucketed':executed_pairs=int(so[-1])
 elif method.startswith('scan'):executed_pairs=int(np.sum(((sizes[hr]+tile-1)//tile)*tile))
 else:executed_pairs=useful_pairs
 result=dict(wall_ms=elapsed,stages_gpu_event_envelope_ms=times,host_stage_end_ms=dict(hostmarks),host_outside_event_envelope_ms=elapsed-sum(times.values()),score_bytes=scorebytes,live_pool_bytes=live,device_allocated_bytes=capacity-free,metadata=meta,useful_pairs=useful_pairs,unique_candidate_rows=union_rows,weighted_real_reuse=useful_pairs/union_rows,union_dense_pairs=B*union_rows,union_dense_extra_pairs=B*union_rows-useful_pairs,executed_tile_pairs=executed_pairs,pair_padding=executed_pairs/useful_pairs,K_useful=200,K_executed=Kexec,executed_flops=executed_pairs*2*Kexec,useful_flops=useful_pairs*400,active_lists=int(np.count_nonzero(hcount)),route_sha256=hashlib.sha256(hr.tobytes()).hexdigest(),graph_gpu_span_ms=None)
 if graph:
  # Input/route/grouping/metadata packing remain outside this pre-grouped replay.
  stream=cp.cuda.Stream(non_blocking=True)
  def dispatch():core();merge()
  with stream:
   if method in ('grouped','exactbucketed','grouped_fast'):
    assert gblas.lib.cublasSetStream_v2(gblas.handle,C.c_void_p(stream.ptr))==0
   dispatch();stream.synchronize();a,b=cp.cuda.Event(),cp.cuda.Event();stream.begin_capture();assert record_external(C.c_void_p(a.ptr),C.c_void_p(stream.ptr),1)==0;dispatch();assert record_external(C.c_void_p(b.ptr),C.c_void_p(stream.ptr),1)==0;g=stream.end_capture()
  g.launch(stream);stream.synchronize();tt=[]
  for _ in range(3):
   g.launch(stream);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b))
  result['graph_gpu_span_ms']=tt
  if method in ('grouped','exactbucketed','grouped_fast'):assert gblas.lib.cublasSetStream_v2(gblas.handle,C.c_void_p(cp.cuda.Stream.null.ptr))==0
 return ans,hr,result
methods=['grouped_fast','grouped_fast_1024']
if args.profile:
 B=1024
 for _ in range(2):run(q[:B],args.profile)
 cp.cuda.runtime.profilerStart();run(q[:B],args.profile);cp.cuda.runtime.profilerStop();print('PROFILE_COMPLETE',flush=True);sys.exit()
# Genuine held-out tuning queries; test2048 answers are untouched until choices freeze.
choices={}
for B in ([128] if args.smoke else [128,1024]):
 scores={}
 for method in methods:
  run(validation[:B],method)
  tt=[]
  for rep in range(1 if args.smoke else 2):
   _,_,r=run(validation[:B],method,graph=rep==0);tt.append(r['wall_ms']);r.update(batch=B,method=method,repeat=rep);tuning.append(r);save()
  scores[method]=float(np.median(tt));print('TUNE',B,method,scores[method],flush=True)
 choices[B]=[min(methods,key=scores.get)];print('FROZEN',B,choices[B],flush=True)
(ROOT/'frozen_choices_fast.json').write_text(json.dumps(choices,indent=2))
for B,chosen in choices.items():
 for rep in range(1 if args.smoke else args.reps):
  for lo in range(0,128 if args.smoke else len(q),B):
   for method in (chosen if rep%2==0 else chosen[::-1]):
    ans,routes,r=run(q[lo:lo+B],method,graph=rep==0);key=(B,lo)
    if key not in refs:refs[key]=ans.copy();route_refs[key]=routes.copy();np.save(ROOT/f'routes_b{B}_{lo}.npy',routes)
    assert np.array_equal(routes,route_refs[key]),('route mismatch',B,lo,method)
    agreement=np.array([set(a)==set(b) for a,b in zip(ans,refs[key])]);rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+B])])
    np.save(ROOT/f'answers_b{B}_{lo}_{method}_r{rep}.npy',ans)
    if not agreement.all():
     mismatch=np.flatnonzero(~agreement);audit=[]
     for j in mismatch:
      union=np.union1d(ans[j],refs[key][j]);sv=base[union].astype(np.float64)@q[lo+j].astype(np.float64);audit.append(dict(query=int(lo+j),ids=union.tolist(),fp64_scores=sv.tolist(),answers=ans[j].tolist(),reference=refs[key][j].tolist()))
     (ROOT/f'mismatch_b{B}_{lo}_{method}_r{rep}.json').write_text(json.dumps(audit,indent=2))
    r.update(batch=B,lo=lo,method=method,repeat=rep,recall=float(rec.mean()),top10_set_agreement=float(agreement.mean()),mismatch_queries=int(np.sum(~agreement)));rows.append(r);save();print('TEST',B,lo,method,rep,r['wall_ms'],r['recall'],r['top10_set_agreement'],flush=True)
print('COMPLETE',flush=True)
