"""Real BIGANN dense-union FP16 GEMM control. Prepare now; GPU execution scheduled separately.

Every query keeps exactly its original 20,000 eligible candidates. Dense GEMM
evaluates the batch union, but only original membership reaches top10.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,ctypes as C,hashlib,json,socket,time,functools
from pathlib import Path
import numpy as np

UNION_KERNELS=r'''
extern "C" __global__ void union_pack(
 const unsigned char*x,const unsigned char*q,const long long*first,
 __half*ux,__half*uq,unsigned*xnorm,unsigned*qnorm,int U,int B){
 int u=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
 if(u<U){
  unsigned n=0;U64 src=(U64)first[u]*128;
  for(int j=l;j<128;j+=32){unsigned a=x[src+j];ux[(U64)u*128+j]=__float2half_rn(float(a));n+=a*a;}
  for(int k=16;k;k/=2)n+=__shfl_down_sync(0xffffffff,n,k);
  if(l==0)xnorm[u]=n;
 }
 if(u<B){
  unsigned n=0;
  for(int j=l;j<128;j+=32){unsigned a=q[u*128+j];uq[u*128+j]=__float2half_rn(float(a));n+=a*a;}
  for(int k=16;k;k/=2)n+=__shfl_down_sync(0xffffffff,n,k);
  if(l==0)qnorm[u]=n;
 }
}
extern "C" __global__ void union_eligible_keys(
 const float*dot,const unsigned*xnorm,const unsigned*qnorm,
 const long long*inverse,const unsigned*ids,U64*keys,int U,int R){
 int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 if(i<R){U64 p=(U64)r*R+i,u=(U64)inverse[p];
  float d=float(xnorm[u]+qnorm[r])-2.f*dot[(U64)r*U+u];
  keys[p]=((U64)__float2uint_rn(d)<<32)|ids[p];
 }
}
'''

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True)
 ap.add_argument('--batches',default='8,32,128');ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--graph-repeats',type=int,default=5)
 a=ap.parse_args();assert a.repeats>=1 and a.graph_repeats>=1
 assert socket.gethostname().split('.')[0]=='cloudsys02'
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1','Run only on the separately scheduled physical GPU1'
 assert os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
 P=Path(a.data);OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=False)
 sources=[Path(__file__),Path(__file__).with_name('bigann_kernels.cu'),Path(__file__).with_name('grouped_blas.py')]
 source_hashes={str(p):sha(p) for p in sources};snap=OUT/'source';snap.mkdir()
 for p in sources:(snap/p.name).write_bytes(p.read_bytes())
 manifest=json.loads((P/'manifest.json').read_text());assert manifest['complete']
 for name in ['vectors.npy','ids.npy','queries.npy','qids.npy','reference_keys.npy']:
  assert sha(P/name)==manifest['outputs'][name]['sha256'],('input hash',name)
 X=np.load(P/'vectors.npy',mmap_mode='r');IDs=np.load(P/'ids.npy',mmap_mode='r');Q=np.load(P/'queries.npy',mmap_mode='r');REF=np.load(P/'reference_keys.npy')
 assert X.shape==(1024,20000,128) and X.dtype==np.uint8 and IDs.shape==(1024,20000) and IDs.dtype==np.uint32
 assert Q.shape==(1024,128) and Q.dtype==np.uint8 and REF.shape==(1024,10) and REF.dtype==np.uint64
 import cupy as cp
 from grouped_blas import GroupedBlas,_library
 cp.get_default_memory_pool().set_limit(size=32*1024**3)
 stream=cp.cuda.Stream(non_blocking=True);stream.use();blas=GroupedBlas(stream,precision='fp16_fp32')
 initial_free,total=cp.cuda.runtime.memGetInfo();R=20000
 code=sources[1].read_text()+'\n'+UNION_KERNELS
 mod=cp.RawModule(code=code,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
 fn={n:mod.get_function(n) for n in ['union_pack','union_eligible_keys','select256','merge1024','warp_u8']}
 one=C.c_float(1);zero=C.c_float(0);V=C.c_void_p
 rows=[];tuning=[];graph_rows=[];diagnostics=[];confirmed=0
 def save(complete=False,error=None):
  j=dict(complete=complete,error=error,rows=rows,tuning=tuning,graphs=graph_rows,diagnostics=diagnostics,confirmed_query_instances=confirmed,source_sha256=source_hashes,input_manifest_sha256=sha(P/'manifest.json'),blas=blas.info,precision='FP16 inputs exact for uint8; FP32 output and compute32F=68; default math plus DISALLOW_REDUCED_PRECISION_REDUCTION=16; TF32 override0. Tensor-core use requires profiler evidence.',scope='Fixed real candidates, host payload through returned exact top10. No candidate generation, NVMe supply or arrival-batching delay. Dense-union extra candidates are masked by original membership before selection.',graph_scope='Fixed device input and preconstructed GPU unique/index/inverse metadata; graph includes GPU gather/FP16 conversion/norm, all dense GEMM pairs, eligible-only distance reconstruction, local/global selection. Excludes unique, allocations, H2D and D2H. GPU graph span is not profiler kernel-time sum.',memory_budget_GiB=32)
  tmp=OUT/'results.json.tmp';tmp.write_text(json.dumps(j,indent=2));tmp.replace(OUT/'results.json')
 def stamp():e=cp.cuda.Event();e.record(stream);return e
 def on_stream(call):
  @functools.wraps(call)
  def wrapped(*args,**kwargs):
   # Do not rely on a one-time stream.use() surviving another wrapper's context.
   # Avoid nesting the same stream context when pipeline methods call each other.
   if cp.cuda.get_current_stream().ptr==stream.ptr:return call(*args,**kwargs)
   with stream:return call(*args,**kwargs)
  return wrapped
 class Batch:
  @on_stream
  def __init__(self,B):
   self.B=B;self.pin=cp.cuda.alloc_pinned_memory(B*R*128);self.hx=np.frombuffer(self.pin,np.uint8,count=B*R*128).reshape(B,R,128)
   self.ip=cp.cuda.alloc_pinned_memory(B*R*4);self.hi=np.frombuffer(self.ip,np.uint32,count=B*R).reshape(B,R)
   self.qp=cp.cuda.alloc_pinned_memory(B*128);self.hq=np.frombuffer(self.qp,np.uint8,count=B*128).reshape(B,128)
   self.dx=cp.empty(self.hx.shape,cp.uint8);self.di=cp.empty(self.hi.shape,cp.uint32);self.dq=cp.empty(self.hq.shape,cp.uint8)
   self.keys=cp.empty((B,R),cp.uint64);self.partial=cp.empty((B,((R+255)//256)*10),cp.uint64);self.out=cp.empty((B,10),cp.uint64)
  @on_stream
  def stage(self,lo):
   np.copyto(self.hx,X[lo:lo+self.B]);np.copyto(self.hi,IDs[lo:lo+self.B]);np.copyto(self.hq,Q[lo:lo+self.B])
   self.dx.set(self.hx,stream=stream);self.di.set(self.hi,stream=stream);self.dq.set(self.hq,stream=stream)
  @on_stream
  def group(self):
   # cp.unique may synchronize internally to determine its dynamic output shape.
   # That host synchronization and all new output allocations are in main wall time.
   self.union,self.first,self.inverse=cp.unique(self.di.ravel(),return_index=True,return_inverse=True)
   self.first=self.first.astype(cp.int64,copy=False);self.inverse=self.inverse.astype(cp.int64,copy=False)
   self.U=int(self.union.size)
   self.xh=cp.empty((self.U,128),cp.float16);self.qh=cp.empty((self.B,128),cp.float16)
   self.xnorm=cp.empty(self.U,cp.uint32);self.qnorm=cp.empty(self.B,cp.uint32)
   # Row-major [B,U] is column-major [U,B] for cuBLAS.
   self.dot=cp.empty((self.B,self.U),cp.float32)
  @on_stream
  def pack(self):fn['union_pack'](((self.U+7)//8,),(256,),(self.dx,self.dq,self.first,self.xh,self.qh,self.xnorm,self.qnorm,np.int32(self.U),np.int32(self.B)),stream=stream)
  @on_stream
  def gemm(self):
   # xh row-major[U,128] -> col-major[128,U], opT; qh -> [128,B], opN.
   status=blas.lib.cublasGemmEx(blas.handle,1,0,self.U,self.B,128,C.byref(one),V(self.xh.data.ptr),2,128,V(self.qh.data.ptr),2,128,C.byref(zero),V(self.dot.data.ptr),0,self.U,68,-1)
   if status:raise RuntimeError(('union GemmEx status',status))
  @on_stream
  def select(self):
   fn['union_eligible_keys'](((R+255)//256,self.B),(256,),(self.dot,self.xnorm,self.qnorm,self.inverse,self.di,self.keys,np.int32(self.U),np.int32(R)),stream=stream)
   fn['select256'](((R+255)//256,self.B),(128,),(self.keys,self.partial,np.int32(R)),stream=stream)
   assert self.partial.shape[1]<=1024
   fn['merge1024']((1,self.B),(256,),(self.partial,self.out,np.int32(self.partial.shape[1])),stream=stream)
  @on_stream
  def pipeline(self):self.pack();self.gemm();self.select()
  @on_stream
  def run(self,lo,sync_stages=False):
   stream.synchronize();t=time.perf_counter_ns();last=t;marks={};ev=[('start',stamp())] if sync_stages else [];walls={}
   for name,call in [('host_copy_h2d',lambda:self.stage(lo)),('gpu_unique_allocate',self.group),('gather_fp16_norm',self.pack),('dense_gemm',self.gemm),('eligible_keys_top10',self.select)]:
    call()
    if sync_stages:ev.append((name,stamp()));stream.synchronize()
    end=time.perf_counter_ns();walls[name]=(end-last)/1e6;marks[name]=(end-t)/1e6;last=end
   ans=cp.asnumpy(self.out,stream=stream);end=time.perf_counter_ns();walls['d2h']=(end-last)/1e6
   wall=(end-t)/1e6;gpu={}
   # Ordinary headline wall stops at returned D2H and records no CUDA events.
   # Memory queries, output hashing and diagnostic postprocessing are outside it.
   if sync_stages:
    ev.append(('d2h',stamp()));ev[-1][1].synchronize()
    gpu={ev[i][0]:float(cp.cuda.get_elapsed_time(ev[i-1][1],ev[i][1])) for i in range(1,len(ev))}
   free,_=cp.cuda.runtime.memGetInfo();live=cp.get_default_memory_pool().used_bytes();assert live<=32*1024**3 and initial_free-free<=32*1024**3
   return ans,dict(row_begin=lo,row_end=lo+self.B,batch=self.B,wall_ms=wall,stage_gpu_event_envelope_ms=gpu,cuda_event_instrumentation=sync_stages,host_phase_wall_ms=walls,host_phase_wall_scope='synchronized actual completion stages' if sync_stages else 'actual host issue/blocked spans; asynchronous GPU completion is not implied at each boundary',host_stage_end_ms=marks,sync_stages=sync_stages,union_candidates=self.U,useful_pairs=self.B*R,dense_pairs=self.B*self.U,score_bytes=int(self.dot.nbytes),pool_live_bytes=live,pool_reserved_bytes=cp.get_default_memory_pool().total_bytes(),device_allocated_delta_bytes=initial_free-free,output_sha256=hashlib.sha256(ans.tobytes()).hexdigest())
  @on_stream
  def audit_group(self,lo,all_distances=False):
   u,f,iv=np.unique(np.asarray(IDs[lo:lo+self.B]).ravel(),return_index=True,return_inverse=True)
   assert np.array_equal(cp.asnumpy(self.union,stream=stream),u) and np.array_equal(cp.asnumpy(self.first,stream=stream),f) and np.array_equal(cp.asnumpy(self.inverse,stream=stream),iv)
   if all_distances:
    direct=cp.empty_like(self.keys);fn['warp_u8'](((R+7)//8,self.B),(256,),(self.dx,self.dq,self.di,direct,np.int32(R)),stream=stream)
    assert bool(cp.array_equal(direct,self.keys).get(stream=stream)),'all eligible integer distances differ'
 @on_stream
 def graph_time(batch):
  batch.pipeline();stream.synchronize()
  rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'));record=rt.cudaEventRecordWithFlags;record.argtypes=[V,V,C.c_uint];record.restype=C.c_int
  st=cp.cuda.Event();en=cp.cuda.Event();t=time.perf_counter_ns();stream.begin_capture()
  assert record(V(st.ptr),V(stream.ptr),1)==0
  batch.pipeline()
  assert record(V(en.ptr),V(stream.ptr),1)==0
  graph=stream.end_capture();capture_ms=(time.perf_counter_ns()-t)/1e6
  graph.launch(stream);en.synchronize();gpu=[];host=[]
  for _ in range(a.graph_repeats):
   t=time.perf_counter_ns();graph.launch(stream);en.synchronize();host.append((time.perf_counter_ns()-t)/1e6);gpu.append(float(cp.cuda.get_elapsed_time(st,en)))
  assert np.array_equal(cp.asnumpy(batch.out,stream=stream),REF[128:128+batch.B])
  return dict(batch=batch.B,row_begin=128,union_candidates=batch.U,graph_gpu_span_ms=gpu,replay_host_wait_ms=host,capture_host_ms=capture_ms,score_bytes=int(batch.dot.nbytes))
 try:
  for B in map(int,a.batches.split(',')):
   assert B in [8,32,128] and 128%B==0 and 896%B==0
   batch=Batch(B)
   # First128 rows: compile/warmup/correctness only, never confirmation.
   for lo in range(0,128,B):
    ans,row=batch.run(lo);assert np.array_equal(ans,REF[lo:lo+B]);row['scope']='compile_warmup_first128';tuning.append(row)
    if lo==0:batch.audit_group(lo,all_distances=True)
   ans,row=batch.run(128,sync_stages=True);assert np.array_equal(ans,REF[128:128+B]);row['scope']='separate_synchronized_stage_diagnostic';diagnostics.append(row)
   batch.audit_group(128,all_distances=True);graph_rows.append(graph_time(batch));save()
   for rep in range(a.repeats):
    answers=[];round_rows=[]
    for lo in range(128,1024,B):
     ans,row=batch.run(lo);assert np.array_equal(ans,REF[lo:lo+B]),(B,rep,lo,'original-reference mismatch')
     row.update(repeat=rep,scope='host_payload_to_returned_exact_top10',exact_reference_equal=True);round_rows.append(row);answers.append(ans);confirmed+=B
    values=np.concatenate(answers);np.save(OUT/f'answers_b{B}_rep{rep}.npy',values)
    rows.extend(round_rows);save();print(json.dumps(dict(batch=B,repeat=rep,queries=896,total_wall_ms=sum(r['wall_ms'] for r in round_rows),output_sha256=hashlib.sha256(values.tobytes()).hexdigest())),flush=True)
   del batch;cp.get_default_memory_pool().free_all_blocks()
  assert source_hashes=={str(p):sha(p) for p in sources};save(complete=True);print('COMPLETE',flush=True)
 except BaseException as ex:
  save(complete=False,error=repr(ex));raise
 finally:blas.close()

if __name__=='__main__':main()
