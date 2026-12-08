"""Independent exact BIGANN INT8->INT32 cuBLAS baseline.
CPU proof creates no CUDA context. --smoke/--run/--profile require a scheduled GPU.
No runtime-selected method is called Tensor Core accelerated without profiler proof.
"""
import os,sys,time,json,hashlib,ctypes as C,argparse,socket,functools
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def cpu_proof(data):
 import numpy as np
 x=np.load(data/'vectors.npy',mmap_mode='r');q=np.load(data/'queries.npy',mmap_mode='r')
 ids=np.load(data/'ids.npy',mmap_mode='r');ref=np.load(data/'reference_keys.npy')
 checks=[]
 for lo in (0,127,128,129,1023):
  a=x[lo].astype(np.int64);b=q[lo].astype(np.int64);sa=a-128;sb=b-128
  d=((a-b)**2).sum(1);ds=(sa*sa).sum(1)+(sb*sb).sum()-2*(sa*sb).sum(1)
  assert np.array_equal(d,ds)
  assert np.array_equal(sa.astype(np.int8).astype(np.int64),sa)
  key=(ds.astype(np.uint64)<<np.uint64(32))|ids[lo].astype(np.uint64)
  assert np.array_equal(np.sort(key)[:10],ref[lo])
  checks.append(dict(query=lo,all_candidate_distances_equal=True,old_reference_equal=True))
 vals=np.arange(256,dtype=np.int64);shift=vals-128
 assert np.array_equal((vals[:,None]-vals[None,:])**2,shift[:,None]**2+shift[None,:]**2-2*shift[:,None]*shift[None,:])
 return dict(status='pass',checks=checks,exhaustive_one_dimension_pairs=256**2,
  signed_range=[-128,127],max_norm=128*128*128,max_abs_dot_bound=128*128*128,
  intermediate_abs_bound=4*128*128*128,max_l2=128*255**2,
  proof='Lossless x-128 and q-128 preserve difference; INT32 norm+normq-2dot never overflows for D128. No quantization/rounding.',
  scope='Remote CPU only. Not cuBLAS support, GPU correctness, Tensor Core use, or performance evidence.')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True)
 mode=ap.add_mutually_exclusive_group(required=True)
 mode.add_argument('--cpu-proof',action='store_true');mode.add_argument('--smoke',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--profile',action='store_true')
 ap.add_argument('--batches',default='1,8,32,128');ap.add_argument('--columns',default='1,4');ap.add_argument('--reps',type=int,default=3)
 a=ap.parse_args();assert socket.gethostname().split('.')[0]=='cloudsys02'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);data=Path(a.data)
 assert str(out).startswith('/dev/shm/'),'System disk is full: output must use /dev/shm'
 if a.cpu_proof:
  result=cpu_proof(data);(out/'cpu_proof.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1','GPU1 exclusive scheduled window required'
 assert os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
 for key,sub in [('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg-cache')]:
  os.environ.setdefault(key,str(ROOT/sub));assert os.environ[key].startswith('/dev/shm/');Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
 import numpy as np,cupy as cp
 from grouped_blas import _library,inspect_library
 cp.get_default_memory_pool().set_limit(size=32*1024**3)
 X=np.load(data/'vectors.npy',mmap_mode='r');Q=np.load(data/'queries.npy',mmap_mode='r');IDs=np.load(data/'ids.npy',mmap_mode='r');REF=np.load(data/'reference_keys.npy')
 assert X.shape==(1024,20000,128) and X.dtype==np.uint8 and Q.shape==(1024,128) and Q.dtype==np.uint8
 assert IDs.shape==(1024,20000) and IDs.dtype==np.uint32 and REF.shape==(1024,10)
 R=20000;files=[Path(__file__),ROOT/'bigann_int8_kernels.cu',ROOT/'bigann_kernels.cu',ROOT/'grouped_blas.py']
 hashes={p.name:digest(p) for p in files}
 source=(ROOT/'bigann_kernels.cu').read_text()+'\n'+(ROOT/'bigann_int8_kernels.cu').read_text()
 mod=cp.RawModule(code=source,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
 fn={n:mod.get_function(n) for n in ('convert_i8','make_keys_i8','select256','merge1024')}
 st=cp.cuda.Stream(non_blocking=True)
 def scoped(f):
  @functools.wraps(f)
  def call(*args,**kwargs):
   prev=cp.cuda.get_current_stream();st.use()
   try:return f(*args,**kwargs)
   finally:prev.use()
  return call
 V=C.c_void_p;I=C.c_int;LL=C.c_longlong
 lib=C.CDLL(_library('libcublas.so.12','cublas'))
 signatures={'cublasCreate_v2':[C.POINTER(V)],'cublasDestroy_v2':[V],
  'cublasSetStream_v2':[V,V],'cublasSetMathMode':[V,I],'cublasGetMathMode':[V,C.POINTER(I)],'cublasSetPointerMode_v2':[V,I],
  'cublasGemmStridedBatchedEx':[V,I,I,I,I,I,V,V,I,I,LL,V,I,I,LL,V,V,I,I,LL,I,I,I]}
 for name,types in signatures.items():f=getattr(lib,name);f.argtypes=types;f.restype=I
 def check(status,label):
  if status:raise RuntimeError((label,int(status)))
 h=V();check(lib.cublasCreate_v2(C.byref(h)),'create')
 check(lib.cublasSetStream_v2(h,V(st.ptr)),'stream');check(lib.cublasSetPointerMode_v2(h,0),'host pointers');check(lib.cublasSetMathMode(h,0),'default math')
 actual=I();check(lib.cublasGetMathMode(h,C.byref(actual)),'get math');assert actual.value==0
 rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'));record=rt.cudaEventRecordWithFlags;record.argtypes=[V,V,C.c_uint];record.restype=I
 one=I(1);zero=I(0);rows=[];warm=[];support=[];answers=[]
 result=dict(complete=False,rows=rows,warmup=warm,support=support,answers=answers,sources=hashes,
  blas=inspect_library(),math_mode=0,compute_type=72,input_type=3,output_type=10,
  tensor_core_execution='Unverified: API success alone is not Tensor Core evidence',
  precision='u8 shifted losslessly to s8; INT32 dot/norm/L2; exact uint64 distance+ID keys',
  scope='Frozen real candidates; no candidate generation/storage/arrival batching delay. Ordinary host wall has no timing-event instrumentation.',
  graph_scope='Explicit external event nodes inside graph; GPU scheduling span, not profiler kernel activity sum. Conversion+GEMM+keys+top10 included in full graph; fixed metadata/setup and H2D/D2H excluded.',
  pool_cap_bytes=32*1024**3)
 def save():(out/'results.json').write_text(json.dumps(result,indent=2))
 try:
  for B in map(int,a.batches.split(',')):
   assert B in (1,8,32,128)
   if a.smoke and B not in (1,8):continue
   for N in map(int,a.columns.split(',')):
    assert N in (1,4,8,16),'Explicit documented-shape probes only'
    # Every instance starts at 16-byte aligned A/B/C addresses, dimensions M/K,
    # and leading dimensions are multiples of 4. N=1 is documented legal too.
    arrays={};pins=[]
    def pinned(shape,dtype):
     count=int(np.prod(shape));p=cp.cuda.alloc_pinned_memory(count*np.dtype(dtype).itemsize);pins.append(p)
     return np.frombuffer(p,dtype=dtype,count=count).reshape(shape)
    hx=pinned((B,R,128),np.uint8);hi=pinned((B,R),np.uint32);hq=pinned((B,128),np.uint8)
    @scoped
    def allocate():
     for name,shape,dt in [('dx',(B,R,128),cp.uint8),('di',(B,R),cp.uint32),('dq',(B,128),cp.uint8),
       ('sx',(B,R,128),cp.int8),('sq',(B,N,128),cp.int8),('nx',(B,R),cp.int32),('nq',(B,),cp.int32),
       ('dot',(B,N,R),cp.int32),('keys',(B,R),cp.uint64),('part',(B,((R+255)//256)*10),cp.uint64),('out',(B,10),cp.uint64),('eviction',(8*1024**2,),cp.uint32)]:
      arrays[name]=cp.empty(shape,dt)
     arrays['eviction'].fill(0)
    t=time.perf_counter_ns();allocate();st.synchronize();allocation_ms=(time.perf_counter_ns()-t)/1e6
    for name in ('sx','sq','dot'):assert arrays[name].data.ptr%16==0
    def ptr(name):return V(arrays[name].data.ptr)
    args=(h,1,0,R,N,128,C.byref(one),ptr('sx'),3,128,R*128,ptr('sq'),3,128,N*128,C.byref(zero),ptr('dot'),10,R,N*R,B,72,-1)
    @scoped
    def stage(lo):
     np.copyto(hx,X[lo:lo+B]);np.copyto(hi,IDs[lo:lo+B]);np.copyto(hq,Q[lo:lo+B])
     arrays['dx'].set(hx,stream=st);arrays['di'].set(hi,stream=st);arrays['dq'].set(hq,stream=st)
    @scoped
    def convert():fn['convert_i8'](((R+7)//8,B),(256,),(arrays['dx'],arrays['dq'],arrays['sx'],arrays['sq'],arrays['nx'],arrays['nq'],R,N),stream=st)
    @scoped
    def gemm():check(lib.cublasGemmStridedBatchedEx(*args),'int8 strided GEMM')
    @scoped
    def keys():fn['make_keys_i8'](((R+255)//256,B),(256,),(arrays['dot'],arrays['nx'],arrays['nq'],arrays['di'],arrays['keys'],R,N),stream=st)
    @scoped
    def select():
     fn['select256'](((R+255)//256,B),(128,),(arrays['keys'],arrays['part'],R),stream=st)
     fn['merge1024']((1,B),(256,),(arrays['part'],arrays['out'],arrays['part'].shape[1]),stream=st)
    @scoped
    def resident():convert();gemm();keys();select()
    @scoped
    def run(lo):
     begin=time.perf_counter_ns();stage(lo);resident();ans=cp.asnumpy(arrays['out'],stream=st)
     return ans,(time.perf_counter_ns()-begin)/1e6
    @scoped
    def graph_time(call,touch=False):
     call();st.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();st.begin_capture()
     try:
      check(record(V(start.ptr),V(st.ptr),1),'event start');call();check(record(V(end.ptr),V(st.ptr),1),'event end');graph=st.end_capture()
     except BaseException:
      try:st.end_capture()
      except BaseException:pass
      raise
     graph.launch(st);end.synchronize();times=[]
     for _ in range(5):
      if touch:cp.add(arrays['eviction'],np.uint32(1),out=arrays['eviction'])
      graph.launch(st);end.synchronize();times.append(cp.cuda.get_elapsed_time(start,end))
     return times
    ledger=dict(batch=B,columns=N,useful_pairs=B*R,api_pairs=B*R*N,api_pair_padding=N,
     signed_candidate_payload_bytes=B*R*128,signed_candidate_byte_ratio_to_raw=1,
     padded_query_bytes=B*N*128,score_bytes=B*N*R*4,eligible_score_columns=1,
     scratch_arrays_bytes={k:int(v.nbytes) for k,v in arrays.items()},
     explicit_device_array_bytes=sum(int(v.nbytes) for v in arrays.values()),
     pinned_payload_bytes=hx.nbytes+hi.nbytes+hq.nbytes,allocation_ms=allocation_ms,
     metadata='Fixed scalar ctypes descriptors and strides, no pointer-array upload; allocation outside ordinary samples.',
     pool_live_bytes=cp.get_default_memory_pool().used_bytes())
    stage(0);convert();st.synchronize();status=int(lib.cublasGemmStridedBatchedEx(*args))
    support.append(dict(batch=B,columns=N,status=status,scope='Actual first dispatch status; no silent dtype/layout fallback'))
    if status:
     save()
     if status not in (7,8,15):raise RuntimeError(('unexpected API failure',status))
     st.synchronize();arrays.clear();pins.clear();del hx,hi,hq;cp.get_default_memory_pool().free_all_blocks();continue
    st.synchronize()
    # Full candidate-key parity at three real locations catches strides/sign/padding.
    for lo in (0,128,129):
     ans,_=run(lo);assert np.array_equal(ans,REF[lo:lo+B]),(B,N,lo,'old REF')
     hostkeys=cp.asnumpy(arrays['keys'],stream=st)
     for r in range(B):
      d=((X[lo+r].astype(np.int64)-Q[lo+r].astype(np.int64))**2).sum(1)
      expected=(d.astype(np.uint64)<<np.uint64(32))|IDs[lo+r].astype(np.uint64)
      assert np.array_equal(hostkeys[r],expected),(B,N,lo,r,'all distances')
     if N>1:assert not np.any(cp.asnumpy(arrays['dot'],stream=st)[:,1:,:]),(B,N,'dummy dots')
    support[-1]['all_candidate_checks']=[0,128,129];support[-1]['correct']=True
    if a.smoke:
     rows.append(dict(scope='smoke_correctness',**ledger));save();arrays.clear();pins.clear();del hx,hi,hq;cp.get_default_memory_pool().free_all_blocks();continue
    if a.profile:
     stage(128);resident();st.synchronize();cp.cuda.runtime.profilerStart()
     try:resident();st.synchronize()
     finally:cp.cuda.runtime.profilerStop()
     rows.append(dict(scope='profiler_range_conversion_gemm_keys_top10',**ledger));save();arrays.clear();pins.clear();del hx,hi,hq;cp.get_default_memory_pool().free_all_blocks();continue
    tw=[]
    for lo in range(0,128,B):
     ans,ms=run(lo);assert np.array_equal(ans,REF[lo:lo+B]);tw.append(ms)
    warm.append(dict(batch=B,columns=N,first_query=0,count=128,wall_ms=tw))
    stage(128);resident();st.synchronize()
    full=graph_time(resident);touched=graph_time(resident,True);convert();st.synchronize();dist=graph_time(gemm)
    rows.append(dict(scope='resident_fixed_batch_graph',graph_gpu_span_ms=full,graph_after_32MiB_touch_ms=touched,
     distance_graph_span_ms=dist,distance_scope='GEMM only on already converted signed input; excludes norms/conversion/keys/top10',**ledger))
    saved=[]
    for rep in range(a.reps):
     times=[]
     for lo in range(128,len(X),B):
      ans,ms=run(lo);assert np.array_equal(ans,REF[lo:lo+B]),(B,N,rep,lo,'old REF');times.append(ms)
      if rep==0:saved.append(ans)
     rows.append(dict(scope='host_u8_payload_to_returned_exact_top10_keys',batch=B,columns=N,repeat=rep,
      batch_wall_ms=times,confirmation_query_start=128,confirmation_query_count=896,exact_top10_agreement=True))
     save();print('CONFIRMED',B,N,rep,flush=True)
    filename=f'answers_b{B}_n{N}.npy';np.save(out/filename,np.concatenate(saved));answers.append(dict(file=filename,sha256=digest(out/filename)))
    st.synchronize();arrays.clear();pins.clear();del hx,hi,hq;cp.get_default_memory_pool().free_all_blocks();save()
  assert hashes=={p.name:digest(p) for p in files},'Sources changed during experiment'
  result['successful_shapes']=sum(bool(s.get('correct')) for s in support)
  result['status']='pass' if result['successful_shapes'] else 'unsupported_no_performance_claim'
  result['complete']=True;save();print('COMPLETE',flush=True)
 except BaseException as exc:
  result['failure']=repr(exc);save();raise
 finally:st.synchronize();check(lib.cublasDestroy_v2(h),'destroy')

if __name__=='__main__':main()
