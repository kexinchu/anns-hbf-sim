"""Arrival-driven full FP32 scoring using native cuVS filtered brute-force."""
import hashlib,time
from pathlib import Path
import numpy as np
import cupy as cp
from cuvs.neighbors import brute_force,filters

MASK=r'''
extern "C" __global__ void mask(const long long* pages,const unsigned int* labels,
 const unsigned char* allowed,unsigned int* bits,int nv,int nq,int nlist){
 long long word=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 long long words=((long long)nv*nq+31)/32;if(word>=words)return;
 unsigned int v=0;
 for(int b=0;b<32;b++){
  long long pair=word*32+b;if(pair>=(long long)nv*nq)break;
  int q=pair/nv,j=pair%nv;
  long long id=pages[j/2]*2+j%2;
  if(allowed[(long long)q*nlist+labels[id]])v|=1u<<b;
 }
 bits[word]=v;
}
'''

class RawScanner:
 def __init__(self,store,labels,nlist=4096,kernel='native'):
  self.store=store;self.labels=cp.asarray(labels,dtype=cp.uint32);self.nlist=nlist
  self.kernel=kernel
  self.mask=cp.RawKernel(MASK,'mask')
  mod=cp.RawModule(code=Path(__file__).with_name('raw_score.cu').read_text(),options=('--std=c++17',))
  self.score_select=mod.get_function('score_select');self.merge_select=mod.get_function('merge_select')
  self.blas=cp.cuda.device.get_cublas_handle()
  cp.cuda.cublas.setMathMode(self.blas,cp.cuda.cublas.CUBLAS_DEFAULT_MATH)
  self.alpha=np.array(1,np.float32);self.beta=np.array(0,np.float32)
 def finish(self,t,queries,routes):
  s=self.store;assert s.active
  dq=queries if isinstance(queries,cp.ndarray) else cp.asarray(queries,dtype=cp.float32)
  B=len(dq);allow=cp.zeros((B,self.nlist),cp.uint8)
  qnorm=cp.sum(dq*dq,axis=1)
  allow[cp.arange(B)[:,None],cp.asarray(routes)]=1
  best_dist=cp.full((B,10),cp.inf,cp.float32);best_ids=cp.full((B,10),-1,cp.int64)
  scan_logs=[];scan_events=[];copy_events=[];keep=[]
  def scan(data,pp,kind):
   nonlocal best_dist,best_ids
   n=len(pp);nv=n*2;dp=cp.asarray(pp,dtype=cp.int64)
   e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();start=time.perf_counter_ns()
   if self.kernel=='native':
    bitmap=cp.empty((B*nv+31)//32,cp.uint32)
    self.mask(((len(bitmap)+255)//256,),(256,),(dp,self.labels,allow,bitmap,np.int32(nv),np.int32(B),np.int32(self.nlist)))
    native_index=brute_force.build(data.reshape(nv,512),metric='sqeuclidean')
    ii=cp.empty((B,10),cp.int64);dd=cp.empty((B,10),cp.float32)
    brute_force.search(native_index,dq,10,neighbors=ii,distances=dd,prefilter=filters.from_bitmap(bitmap))
    good=(ii>=0)&(ii<nv);safe=cp.clip(ii,0,nv-1)
    global_ids=cp.where(good,dp[safe//2]*2+safe%2,-1);dd=cp.where(good,dd,cp.inf)
   elif self.kernel=='sgemm':
    vectors=data.reshape(nv,512);dot=cp.empty((B,nv),cp.float32)
    cp.cuda.cublas.setStream(self.blas,cp.cuda.get_current_stream().ptr)
    cp.cuda.cublas.sgemm(self.blas,1,0,nv,B,512,self.alpha.ctypes.data,vectors.data.ptr,512,dq.data.ptr,512,self.beta.ctypes.data,dot.data.ptr,nv)
    xn=cp.sum(vectors*vectors,axis=1)
    nt=(nv+127)//128;dd=cp.empty((B,nt*10),cp.float32);global_ids=cp.empty((B,nt*10),cp.int64)
    self.score_select((nt,B),(32,),(dot,qnorm,xn,dp,self.labels,allow,dd,global_ids,np.int32(nv),np.int32(self.nlist),np.int32(nt)))
    while dd.shape[1]>10:
     cols=dd.shape[1];nt=(cols+127)//128;nd=cp.empty((B,nt*10),cp.float32);ni=cp.empty((B,nt*10),cp.int64)
     self.merge_select((nt,B),(32,),(dd,global_ids,nd,ni,np.int32(cols),np.int32(nt)))
     dd,global_ids=nd,ni
   else:raise ValueError(self.kernel)
   merged_d=cp.concatenate((best_dist,dd),axis=1);merged_i=cp.concatenate((best_ids,global_ids),axis=1)
   ix=cp.argsort(merged_d,axis=1)[:,:10]
   best_dist=cp.take_along_axis(merged_d,ix,axis=1);best_ids=cp.take_along_axis(merged_i,ix,axis=1)
   e1.record();scan_events.append((e0,e1))
   # Includes bitmap generation, native norms/distance/selection, merge.
   scan_logs.append(dict(kind=kind,pages=n,upper_bound_dense_pairs=B*nv,begin_ns=start,enqueue_end_ns=time.perf_counter_ns()))
  hits=t.pages[s.map[t.pages]>=0]
  for lo in range(0,len(hits),s.chunk_pages):
   pp=hits[lo:lo+s.chunk_pages]
   data=s.cache[cp.asarray(s.map[pp])]
   scan(data,pp,'cache')
  stream=cp.cuda.get_current_stream()
  while True:
   item=t.ready.get()
   if item is None:break
   slot,pp,eb,ee,log=item;stream.wait_event(ee)
   scan(s.stage[slot][:len(pp)],pp,'arrived_page')
   done=cp.cuda.Event();done.record(stream);t.free.put((slot,done));copy_events.append((eb,ee));log['scan_enqueued_ns']=time.perf_counter_ns()
  t.thread.join()
  if t.error:raise t.error
  answers=cp.asnumpy(best_ids);distances=cp.asnumpy(best_dist);assert np.isfinite(distances).all()
  for log,(e0,e1) in zip(scan_logs,scan_events):log['cuda_ms']=cp.cuda.get_elapsed_time(e0,e1)
  metrics=dict(requested_pages=len(t.pages),hit_pages=len(t.pages)-len(t.misses),miss_pages=len(t.misses),transferred_bytes=len(t.misses)*4096,request_sha256=hashlib.sha256(t.pages.tobytes()).hexdigest(),copy_event_ms=sum(cp.cuda.get_elapsed_time(x,y) for x,y in copy_events),scan_event_ms=sum(x['cuda_ms'] for x in scan_logs),scans=scan_logs,chunks=t.logs,request_origin_ns=t.origin,completed_ns=time.perf_counter_ns(),scope='Real arrival-driven native filtered FP32 brute-force on full pages and GPU cache, host memory supply plus PCIe not HBF')
  s.active=False
  return answers,distances,metrics
