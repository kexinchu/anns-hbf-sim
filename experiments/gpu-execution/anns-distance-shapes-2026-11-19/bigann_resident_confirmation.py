"""Real frozen BIGANN candidates: exact L2, same IDs, same top10 tie-break.
Run only on the explicitly scheduled A6000. No NVMe producer timing here.
"""
import os,sys,time,json,hashlib,ctypes as C,argparse,socket
from pathlib import Path
import numpy as np,cupy as cp
from grouped_blas import GroupedBlas
assert socket.gethostname().split('.')[0]=='cloudsys02'
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
cp.get_default_memory_pool().set_limit(size=32*1024**3)
ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);ap.add_argument('--profile');ap.add_argument('--batches',default='1,8,32,128');a=ap.parse_args()
P=Path(a.data);OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=True)
X=np.load(P/'vectors.npy',mmap_mode='r');IDs=np.load(P/'ids.npy',mmap_mode='r');Q=np.load(P/'queries.npy',mmap_mode='r')
REFERENCE=np.load(P/'reference_keys.npy')
assert X.shape[1:]==(20000,128) and X.dtype==np.uint8 and Q.dtype==np.uint8
R=20000;source=Path(__file__).with_name('bigann_kernels.cu').read_text()
mod=cp.RawModule(code=source,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
fn={n:mod.get_function(n) for n in ['warp_u8','warp_dp','soa_u8','fused64','fused128','fused256','fuseddp64','fuseddp128','fuseddp256','select256','merge1024','convert_f32','convert_f16','make_keys']}
stream=cp.cuda.Stream(non_blocking=True);stream.use();blas=GroupedBlas(stream)
lib=blas.lib;V=C.c_void_p;I=C.c_int;LL=C.c_longlong
lib.cublasGemmStridedBatchedEx.argtypes=[V,I,I,I,I,I,V,V,I,I,LL,V,I,I,LL,V,V,I,I,LL,I,I,I];lib.cublasGemmStridedBatchedEx.restype=I
h16=V();assert lib.cublasCreate_v2(C.byref(h16))==0
assert lib.cublasSetStream_v2(h16,V(stream.ptr))==0
assert lib.cublasSetMathMode(h16,16)==0 # default math, disallow reduced-precision reduction
one=C.c_float(1);zero=C.c_float(0)
rows=[];tuning=[];diagnostics=[];refs={};graphs={}
eviction=cp.zeros(8*1024**2,cp.uint32)
def in_stream(call):
 def scoped(*args,**kwargs):
  previous=cp.cuda.get_current_stream();stream.use()
  try:
   assert cp.cuda.get_current_stream().ptr==stream.ptr
   return call(*args,**kwargs)
  finally:previous.use()
 return scoped
def stamp():e=cp.cuda.Event();e.record(stream);return e
@in_stream
def graph_time(call,n=5,touch_l2=False):
 # Timed event nodes live inside the graph, excluding Python launch/record gaps.
 # This is a GPU graph span, not a sum of profiler kernel-activity durations.
 from grouped_blas import _library
 rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'))
 record=rt.cudaEventRecordWithFlags;record.argtypes=[V,V,C.c_uint];record.restype=I
 call();stream.synchronize();st=cp.cuda.Event();en=cp.cuda.Event()
 stream.begin_capture()
 assert record(V(st.ptr),V(stream.ptr),1)==0
 call()
 assert record(V(en.ptr),V(stream.ptr),1)==0
 g=stream.end_capture();g.launch(stream);en.synchronize();ts=[]
 for _ in range(n):
  if touch_l2:cp.add(eviction,np.uint32(1),out=eviction)
  g.launch(stream);en.synchronize();ts.append(cp.cuda.get_elapsed_time(st,en))
 return ts
for B in map(int,a.batches.split(',')):
 if a.profile and B!=128:continue
 pin=cp.cuda.alloc_pinned_memory(B*R*128);hx=np.frombuffer(pin,np.uint8,count=B*R*128).reshape(B,R,128)
 ip=cp.cuda.alloc_pinned_memory(B*R*4);hi=np.frombuffer(ip,np.uint32,count=B*R).reshape(B,R)
 qp=cp.cuda.alloc_pinned_memory(B*128);hq=np.frombuffer(qp,np.uint8,count=B*128).reshape(B,128)
 dx=cp.empty(hx.shape,cp.uint8);di=cp.empty(hi.shape,cp.uint32);dq=cp.empty(hq.shape,cp.uint8);soa=cp.empty((B,128,R),cp.uint8)
 xf=cp.empty(dx.shape,cp.float32);qf=cp.empty(dq.shape,cp.float32);xh=cp.empty(dx.shape,cp.float16);qh=cp.empty(dq.shape,cp.float16)
 norms=cp.empty((B,R),cp.uint32);dot=cp.empty((B,R),cp.float32);keys=cp.empty((B,R),cp.uint64)
 partial={T:cp.empty((B,((R+T-1)//T)*10),cp.uint64) for T in (64,128,256)}
 middle=cp.empty((B,40),cp.uint64);out=cp.empty((B,10),cp.uint64)
 t=time.perf_counter_ns();plan=blas.prepare([(xf[r],qf[r].reshape(128,1),dot[r].reshape(R,1)) for r in range(B)]);plan_wall=(time.perf_counter_ns()-t)/1e6
 @in_stream
 def stage_input(lo):np.copyto(hx,X[lo:lo+B]);np.copyto(hi,IDs[lo:lo+B]);np.copyto(hq,Q[lo:lo+B]);dx.set(hx,stream=stream);di.set(hi,stream=stream);dq.set(hq,stream=stream)
 @in_stream
 def layout(v):
  if v=='soa':cp.copyto(soa,dx.transpose(0,2,1))
  elif v in ('grouped_f32','batched_f32','batched_f16'):
   half=v=='batched_f16';fn['convert_f16' if half else 'convert_f32'](((R+7)//8,B),(256,),(dx,dq,xh if half else xf,qh if half else qf,norms,R))
 @in_stream
 def distance(v):
  if v.startswith('fused'):T=int(v.replace('fuseddp','').replace('fused',''));fn[v](((R+T-1)//T,B),(128,),(dx,dq,di,partial[T],R))
  elif v in ('warp','warpdp','soa'):fn['warp_dp' if v=='warpdp' else v+'_u8'](((R+(255 if v=='soa' else 7))//(256 if v=='soa' else 8),B),(256,),((soa if v=='soa' else dx),dq,di,keys,R))
  elif v in ('grouped_f32','batched_f32'):blas.execute(plan,'grouped' if v=='grouped_f32' else 'bucketed')
  elif v=='batched_f16':
   status=lib.cublasGemmStridedBatchedEx(h16,1,0,R,1,128,C.byref(one),V(xh.data.ptr),2,128,R*128,V(qh.data.ptr),2,128,128,C.byref(zero),V(dot.data.ptr),0,R,R,B,68,-1)
   if status:raise RuntimeError(('half GEMM status',status))
 @in_stream
 def selection(v):
  if v in ('grouped_f32','batched_f32','batched_f16'):fn['make_keys'](((R+255)//256,B),(256,),(dot,norms,dq,di,keys,R))
  T=int(v.replace('fuseddp','').replace('fused','')) if v.startswith('fused') else 256
  if not v.startswith('fused'):fn['select256'](((R+255)//256,B),(128,),(keys,partial[256],R))
  n=partial[T].shape[1]
  if n>1024:
   fn['merge1024'](((n+1023)//1024,B),(256,),(partial[T],middle,n));n=((n+1023)//1024)*10
   # Intermediate kernel writes compact rows using n as the next stride.
   inp=middle
  else:inp=partial[T]
  fn['merge1024']((1,B),(256,),(inp,out,n))
 @in_stream
 def run(v,lo=None,stages=False):
  t=time.perf_counter_ns();ms=[]
  if stages:ms.append(('start',stamp()))
  if lo is not None:stage_input(lo)
  if stages:ms.append(('input_ready',stamp()))
  layout(v)
  if stages:ms.append(('layout',stamp()))
  distance(v)
  if stages:ms.append(('distance_or_fused_local',stamp()))
  selection(v)
  if stages:ms.append(('selection_merge',stamp()))
  ans=cp.asnumpy(out,stream=stream)
  wall=(time.perf_counter_ns()-t)/1e6
  return ans,wall,{ms[i][0]:cp.cuda.get_elapsed_time(ms[i-1][1],ms[i][1]) for i in range(1,len(ms))} if stages else {}
 dedicated=['warp','warpdp','soa','fused64','fused128','fused256','fuseddp64','fuseddp128','fuseddp256']
 variants=dedicated+['grouped_f32','batched_f32','batched_f16']
 stage_input(0);stream.synchronize()
 # Frozen fixed-R service plan is legal; report initialization separately, no invented per-batch shape work.
 for v in variants:run(v)
 reference=run('warp')[0]
 reference_distances=in_stream(lambda:keys.copy())();stream.synchronize()
 assert np.array_equal(reference,REFERENCE[:B]),(B,'old-run reference mismatch')
 for v in variants:
  ans,_,_=run(v);assert np.array_equal(ans,reference),(B,v,'calibration exact top10 mismatch')
  if v in ('warpdp','soa','grouped_f32','batched_f32','batched_f16'):assert bool(cp.array_equal(keys,reference_distances).get()),(B,v,'all candidate distances mismatch')
 if a.profile:
  # nsys must use --capture-range=cudaProfilerApi; initialization, all-path
  # correctness warmups are outside; selected layout, distance and top10 are inside.
  v=a.profile;stream.synchronize()
  cp.cuda.runtime.profilerStart()
  try:layout(v);distance(v);selection(v);stream.synchronize()
  finally:cp.cuda.runtime.profilerStop()
  print('PROFILE_DONE',B,v,'scope=distance_plus_selection_excludes_layout',flush=True);break
 # Tune GPU service on first128 only. Confirm all896 queries on the GPU service metric.
 resident_tune={}
 stage_input(0);stream.synchronize()
 for v in dedicated:
  def tune_gpu(v=v):layout(v);distance(v);selection(v)
  resident_tune[v]=graph_time(tune_gpu,n=5,touch_l2=True)
 best=min(resident_tune,key=lambda v:np.median(resident_tune[v]));chosen=[best,'grouped_f32','batched_f32','batched_f16']
 tuning.append(dict(batch=B,metric='graph_span_after_32MiB_touch_ms',first_query_row=0,query_count=B,rounds=resident_tune,chosen=best))
 print('FROZEN_GPU',B,best,resident_tune,flush=True)
 from grouped_blas import _library
 rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'));record=rt.cudaEventRecordWithFlags;record.argtypes=[V,V,C.c_uint];record.restype=I
 captures={}
 @in_stream
 def capture_service(v):
  layout(v);distance(v);selection(v);stream.synchronize();st=cp.cuda.Event();en=cp.cuda.Event()
  stream.begin_capture();assert record(V(st.ptr),V(stream.ptr),1)==0
  layout(v);distance(v);selection(v)
  assert record(V(en.ptr),V(stream.ptr),1)==0
  g=stream.end_capture();g.launch(stream);stream.synchronize();return g,st,en
 for v in chosen:captures[v]=capture_service(v)
 for rep in range(3):
  times={v:[] for v in chosen};answers={v:[] for v in chosen}
  for lo in range(128,len(X),B):
   for v in chosen[rep:]+chosen[:rep]:
    stage_input(lo);stream.synchronize()
    in_stream(lambda:cp.add(eviction,np.uint32(1),out=eviction))()
    g,st,en=captures[v];g.launch(stream);stream.synchronize()
    ans=cp.asnumpy(out,stream=stream);assert np.array_equal(ans,REFERENCE[lo:lo+B]),(B,v,lo,'resident confirmation oldREF mismatch')
    times[v].append(cp.cuda.get_elapsed_time(st,en));answers[v].append(ans)
  for v in chosen:
   rows.append(dict(batch=B,variant=v,repeat=rep,scope='GPU_resident_all896_confirmation_after_32MiB_touch',graph_gpu_span_ms=times[v],exact_reference_equal=True))
   np.save(OUT/f'answers_b{B}_{v}_r{rep}.npy',np.concatenate(answers[v]))
  print('CONFIRMED_GPU',B,rep,flush=True)
 (OUT/'results.json').write_text(json.dumps(dict(complete=False,rows=rows,tuning=tuning,blas=blas.info,kernel_sha256=hashlib.sha256(source.encode()).hexdigest(),benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='GPU service after uint8 payload resident. First128 tuning, all896 heldout x3. Metadata fixed R initialized outside service; includes layout, distance, local and final top10. 32MiB touch outside timed graph before every replay; no claim of hardware-certified cache eviction. H2D, D2H, host copying, candidate generation and storage excluded.'),indent=2))
 del captures,plan,dx,di,dq,soa,xf,qf,xh,qh,norms,dot,keys,partial,middle,out
 cp.get_default_memory_pool().free_all_blocks()
 continue
blas.close();lib.cublasDestroy_v2(h16)
if not a.profile:
 result=json.loads((OUT/'results.json').read_text());result['complete']=True;(OUT/'results.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',flush=True)
