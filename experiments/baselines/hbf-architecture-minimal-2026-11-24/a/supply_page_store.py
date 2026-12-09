"""Actual GPU static cache and bounded asynchronous full-page host-memory supply.

This is NOT HBF hardware or an NVMe read benchmark. Page IDs address the
row-major data payload (fbin header excluded): 2 x FP32/512D vectors per page.
All CUDA allocations use the caller's allocator so index+cache+workspace share
the same measured resource cap. No skipped bytes are charged as real copies.
"""
from pathlib import Path
import hashlib,queue,struct,threading,time
import numpy as np
import cupy as cp
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'shared'))
from host_gather import gather_pages

class PageStore:
 def __init__(self,base_path,rank_pages,cache_pages,slots=3,chunk_pages=16384,visible_bytes_per_s=0):
  with open(base_path,'rb') as f:self.n,self.dim=struct.unpack('<II',f.read(8))
  assert self.dim==512 and self.n%2==0
  self.base=np.memmap(base_path,dtype='<f4',mode='r',offset=8,shape=(self.n//2,1024))
  self.npages=self.n//2;self.chunk_pages=chunk_pages;self.slots=slots;self.device=cp.cuda.runtime.getDevice()
  self.visible_bytes_per_s=float(visible_bytes_per_s);assert self.visible_bytes_per_s>=0
  self.cache_pages=int(cache_pages);rank=np.asarray(rank_pages,dtype=np.int64)[:cache_pages]
  assert len(rank)==cache_pages and len(np.unique(rank))==len(rank)
  assert not len(rank) or (rank.min()>=0 and rank.max()<self.npages)
  self.map=np.full(self.npages,-1,np.int32);self.map[rank]=np.arange(len(rank),dtype=np.int32)
  self.dmap=cp.asarray(self.map);self.cache=cp.empty((cache_pages,1024),cp.float32)
  self.pin=[cp.cuda.alloc_pinned_memory(chunk_pages*4096) for _ in range(slots)]
  self.host=[np.frombuffer(x,np.float32).reshape(chunk_pages,1024) for x in self.pin]
  self.stage=[cp.empty((chunk_pages,1024),cp.float32) for _ in range(slots)]
  self.copy_stream=cp.cuda.Stream(non_blocking=True)
  self.module=cp.RawModule(code=Path(__file__).with_name('fine.cu').read_text(),options=('--std=c++17',))
  self.gather=self.module.get_function('gather_fine');self.gather_cache=self.module.get_function('gather_cached');self.top10=self.module.get_function('fine_top10')
  t=time.perf_counter_ns()
  for lo in range(0,len(rank),chunk_pages):
   n=min(chunk_pages,len(rank)-lo);gather_pages(self.base,rank[lo:lo+n],self.host[0][:n],workers=6)
   self.cache[lo:lo+n].set(self.host[0][:n]);cp.cuda.get_current_stream().synchronize()
  self.prefill_ns=time.perf_counter_ns()-t
  self.meta=dict(visible_bytes_per_s=self.visible_bytes_per_s,supply_gate_scope='Artificial per-ready-window cumulative miss-byte visibility cap; actual H2D still occurs, stage slots held until visible score; not HBF',host_gather='C++ OpenMP6 workers contiguous-run full-page copies',host_gather_workers=6,page_store_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),stream_kernel_sha256=hashlib.sha256(Path(__file__).with_name('stream_score.cu').read_bytes()).hexdigest(),cache_pages=cache_pages,cache_payload_bytes=cache_pages*4096,cache_map_device_bytes=self.dmap.nbytes,stage_device_bytes=slots*chunk_pages*4096,pinned_bytes=slots*chunk_pages*4096,rank_sha256=hashlib.sha256(rank.tobytes()).hexdigest(),prefill_ns=self.prefill_ns,layout='row-major payload pages; file byte offset=8+4096*page; not physical NVMe/HBF mapping')
  self.streammodule=cp.RawModule(code=Path(__file__).with_name('stream_score.cu').read_text(),options=('--std=c++17',))
  self.score_cached=self.streammodule.get_function('score_cached');self.score_arrival=self.streammodule.get_function('score_arrival');self.select10=self.streammodule.get_function('select10')
  self.active=False

 def begin(self,request_pages):
  assert not self.active;self.active=True
  pages=np.unique(np.asarray(request_pages,dtype=np.int64));assert not len(pages) or (pages[0]>=0 and pages[-1]<self.npages)
  misses=pages[self.map[pages]<0]
  t=Ticket();t.origin=time.perf_counter_ns();t.pages=pages;t.misses=misses;t.ready=queue.Queue(self.slots);t.free=queue.Queue(self.slots);t.logs=[];t.error=None;t.visible_bytes=0;t.visible_wait_ns=0
  for i in range(self.slots):t.free.put((i,None))
  def produce():
   try:
    cp.cuda.Device(self.device).use()
    for lo in range(0,len(misses),self.chunk_pages):
     slot,done=t.free.get()
     if done is not None:done.synchronize()
     pp=misses[lo:lo+self.chunk_pages];n=len(pp);g0=time.perf_counter_ns()
     gather_pages(self.base,pp,self.host[slot][:n],workers=6);g1=time.perf_counter_ns()
     with self.copy_stream:
      eb=cp.cuda.Event();ee=cp.cuda.Event();eb.record();self.stage[slot][:n].set(self.host[slot][:n],stream=self.copy_stream);ee.record()
     log=dict(chunk=len(t.logs),lo=lo,pages=n,bytes=n*4096,host_gather_begin_ns=g0,host_gather_end_ns=g1,copy_submit_ns=time.perf_counter_ns())
     t.logs.append(log);t.ready.put((slot,pp,eb,ee,log))
   except BaseException as ex:t.error=ex
   finally:t.ready.put(None)
  t.thread=threading.Thread(target=produce,daemon=True);t.thread.start();return t

 def finish(self,t,ids,queries,refine_mode='fused'):
  ids=np.ascontiguousarray(ids,dtype=np.int64);B,R=ids.shape;assert R>=10 and R<=4096 and self.active
  assert ids.min()>=0 and ids.max()<self.n
  cpids=cp.asarray(ids);dq=queries if isinstance(queries,cp.ndarray) else cp.asarray(queries,dtype=cp.float32)
  streaming=refine_mode=='stream';all_dist=cp.empty((B,R),cp.float32) if streaming else None;fine=None if streaming else cp.empty((B*R,512),cp.float32);flat=ids.ravel();candidate_pages=flat//2
  order=np.argsort(candidate_pages,kind='stable');sorted_pages=candidate_pages[order];seen=self.map[candidate_pages]>=0
  cache_start=cp.cuda.Event();cache_end=cp.cuda.Event();cache_start.record()
  if streaming:self.score_cached((len(flat),),(128,),(self.cache,self.dmap,cpids,dq,all_dist,np.int32(len(flat)),np.int32(R)))
  else:self.gather_cache((len(flat),),(128,),(self.cache,self.dmap,cpids,fine,np.int32(len(flat)),np.int32(512)))
  cache_end.record()
  score_events=[]
  stream=cp.cuda.get_current_stream();keep=[];cuda_copy=[]
  while True:
   item=t.ready.get()
   if item is None:break
   slot,pp,eb,ee,log=item
   t.visible_bytes+=len(pp)*4096;wait_begin=time.perf_counter_ns()
   if self.visible_bytes_per_s:
    earliest=t.origin+int(t.visible_bytes*1e9/self.visible_bytes_per_s)
    while True:
     remain=earliest-time.perf_counter_ns()
     if remain<=0:break
     time.sleep(remain/1e9)
    log['visible_earliest_ns']=earliest
   else:log['visible_earliest_ns']=None
   log['visible_release_ns']=time.perf_counter_ns();log['visible_cumulative_bytes']=t.visible_bytes;t.visible_wait_ns+=log['visible_release_ns']-wait_begin
   stream.wait_event(ee)
   left=np.searchsorted(sorted_pages,pp[0]);right=np.searchsorted(sorted_pages,pp[-1],side='right')
   dest=order[left:right];loc=np.searchsorted(pp,candidate_pages[dest]);valid=loc<len(pp)
   valid[valid]=pp[loc[valid]]==candidate_pages[dest[valid]];dest=dest[valid];loc=loc[valid]
   if len(dest):
    assert not seen[dest].any();seen[dest]=True
    src=np.ascontiguousarray(loc*2+flat[dest]%2,np.int64);dst=np.ascontiguousarray(dest,np.int64)
    ds=cp.asarray(src);dd=cp.asarray(dst)
    ss=cp.cuda.Event();se=cp.cuda.Event();ss.record()
    if streaming:self.score_arrival((len(dest),),(128,),(self.stage[slot],ds,dd,dq,all_dist,np.int32(len(dest)),np.int32(R)))
    else:self.gather((len(dest),),(128,),(self.stage[slot],ds,dd,fine,np.int32(len(dest)),np.int32(512)))
    se.record();score_events.append((ss,se));keep.extend([ds,dd])
   done=cp.cuda.Event();done.record(stream);t.free.put((slot,done));cuda_copy.append((eb,ee));log['gather_enqueued_ns']=time.perf_counter_ns()
  t.thread.join()
  if t.error:raise t.error
  assert seen.all(),('missing candidate pages',np.count_nonzero(~seen))
  start=cp.cuda.Event();end=cp.cuda.Event();start.record()
  if streaming:
   out=cp.empty((B,10),cp.int64);dist=cp.empty((B,10),cp.float32)
   self.select10((B,),(256,),(all_dist,cpids,out,dist,np.int32(R)),shared_mem=R*4)
  elif refine_mode=='fused':
   all_dist=cp.empty((B,R),cp.float32);out=cp.empty((B,10),cp.int64);dist=cp.empty((B,10),cp.float32)
   self.top10((B,),(256,),(fine,dq,cpids,all_dist,out,dist,np.int32(R),np.int32(512)),shared_mem=R*4)
  elif refine_mode=='native':
   from cuvs.neighbors import refine
   packed=cp.arange(B*R,dtype=cp.int64).reshape(B,R)
   dist=cp.empty((B,10),cp.float32);index=cp.empty((B,10),cp.int64)
   refine(fine,dq,packed,k=10,metric='sqeuclidean',distances=dist,indices=index)
   out=cpids.ravel()[index];all_dist=None
  else:raise ValueError(refine_mode)
  end.record();answer=cp.asnumpy(out);distance=cp.asnumpy(dist);end.synchronize()
  metrics=dict(visible_bytes_per_s=self.visible_bytes_per_s,visible_wait_ns=t.visible_wait_ns,streaming_distance=streaming,cache_score_or_gather_ms=cp.cuda.get_elapsed_time(cache_start,cache_end),arrival_score_or_gather_ms=sum(cp.cuda.get_elapsed_time(a,b) for a,b in score_events),fine_tensor_bytes=0 if streaming else B*R*512*4,requested_pages=len(t.pages),hit_pages=len(t.pages)-len(t.misses),miss_pages=len(t.misses),transferred_bytes=len(t.misses)*4096,request_sha256=hashlib.sha256(t.pages.tobytes()).hexdigest(),copy_event_ms=sum(cp.cuda.get_elapsed_time(a,b) for a,b in cuda_copy),refine_event_ms=cp.cuda.get_elapsed_time(start,end),request_origin_ns=t.origin,completed_ns=time.perf_counter_ns(),chunks=t.logs,scope='Real host-memory gather and H2D complete 4KiB pages; CPU supply and PCIe timings are not HBF timings')
  self.active=False
  return answer,distance,metrics

class Ticket:pass
