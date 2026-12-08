"""Eight-frame paged GPU controller; timing is software execution, not HBF latency."""
from collections import OrderedDict
from pathlib import Path
import time
import numpy as np
class DeviceSearch:
 def __init__(self,x,g,order,codes,centroids):
  import cupy as cp
  self.cp=cp;self.n=len(x);self.centroids=centroids
  assert self.n>0 and x.dtype==np.float32
  assert np.issubdtype(g.dtype,np.integer) and np.issubdtype(order.dtype,np.integer)
  assert centroids.shape==(16,256,8) and np.all(np.isfinite(centroids)) and np.all((centroids>=0)&(centroids<=255))
  assert x.shape==(self.n,128) and g.shape==(self.n,32)
  assert codes.shape==(self.n,16) and codes.dtype==np.uint8
  assert np.array_equal(np.sort(order),np.arange(self.n))
  assert np.all((x>=0)&(x<=255)) and np.all(x==np.rint(x)), 'SIFT integer distance domain required'
  assert np.all(g>=0) and np.all(g<self.n)
  self.order=np.asarray(order,dtype=np.int32);self.inv=np.empty(self.n,np.int32);self.inv[order]=np.arange(self.n)
  # CPU backing pages only. Six complete records and 256 B padding.
  self.pages=np.zeros(((self.n+5)//6,1024),np.int32)
  for r in range(6):
   rows=np.arange(r,self.n,6);self.pages[:len(rows),r*160:r*160+128]=x[order[rows]].view(np.int32)
   self.pages[:len(rows),r*160+128:r*160+160]=g[order[rows]]
  self.do=cp.asarray(self.order);self.di=cp.asarray(self.inv);self.codes=cp.asarray(codes)
  self.frames=cp.empty((8,1024),cp.int32);self.ap=cp.empty(self.n,cp.int64);self.ex=cp.empty(self.n,cp.int32)
  self.exp=cp.empty(self.n,cp.uint8);self.seen=cp.empty(self.n,cp.int32);self.pool=cp.empty(256,cp.int32)
  self.c=cp.empty(9,cp.int32);self.top=cp.empty(10,cp.int32);self.q=cp.empty(128,cp.float32);self.lut=cp.empty((16,256),cp.int64)
  self.pin=cp.cuda.alloc_pinned_memory(4096);self.stage=np.frombuffer(self.pin,np.int32,count=1024)
  self.mailpin=cp.cuda.alloc_pinned_memory(36);self.mail=np.frombuffer(self.mailpin,np.int32,count=9)
  src=Path(__file__).with_suffix('.cu').read_text();self.init=cp.RawKernel(src,'init');self.step=cp.RawKernel(src,'step')
  self.dummy=cp.empty(1,cp.int64)
 def search(self,q,beam,k,trace=False,profile=False):
  assert 10<=beam<=256 and k in (0,1,2,5)
  assert q.shape==(128,) and q.dtype==np.float32
  assert np.all((q>=0)&(q<=255)) and np.all(q==np.rint(q))
  cp=self.cp;times={};events=[]
  def mark(name,fn):
   s=time.perf_counter();res=fn();times[name]=times.get(name,0)+time.perf_counter()-s;return res
  start=time.perf_counter()
  lut=np.rint(np.sum((self.centroids.astype('float64')-q.reshape(16,1,8))**2,axis=2)*256).astype('int64')
  times['lut_cpu']=time.perf_counter()-start
  tr=cp.empty((8192,520),cp.int64) if trace else self.dummy
  def setup():
   self.ap.fill(-1);self.ex.fill(-1);self.exp.fill(0);self.seen.fill(0);self.c.fill(0);self.top.fill(-1)
   self.q.set(q);self.lut.set(lut);self.init((1,),(1,),(self.codes,self.lut,self.ap,self.pool,self.c,np.int32(self.n)))
  mark('setup_enqueue',setup)
  cache=OrderedDict();reads=0
  while True:
   mark('mailbox_wait',lambda:self.c.get(out=self.mail))
   if self.mail[6]:break
   p=int(self.inv[self.mail[7]])//6
   if p in cache:slot=cache.pop(p)
   else:
    slot=cache.popitem(last=False)[1] if len(cache)==8 else len(cache)
    def copy():
     np.copyto(self.stage,self.pages[p]);self.frames[slot].set(self.stage)
    mark('page_stage_enqueue',copy);reads+=1
   cache[p]=slot
   args=(self.frames[slot],self.do,self.di,np.int32(self.n),self.q,self.codes,self.lut,self.ap,self.ex,self.exp,self.seen,self.pool,self.c,self.top,np.int32(beam),np.int32(k),tr,np.int32(trace))
   def launch():
    if profile:
     a=cp.cuda.Event();b=cp.cuda.Event();a.record();self.step((1,),(256,),args);b.record();events.append((a,b))
    else:self.step((1,),(256,),args)
   mark('step_enqueue',launch)
  answer=mark('answer_copy',lambda:self.top.get()).tolist();answer=[i for i in answer if i>=0]
  c=self.mail.copy();history=[]
  if trace:
   for r in tr[:c[1]].get():history.append((r[2:2+r[0]].tolist(),r[8:8+r[1]].tolist(),r[264:264+r[1]].tolist()))
  elapsed=time.perf_counter()-start
  if profile:times['step_device_seconds']=sum(cp.cuda.get_elapsed_time(a,b) for a,b in events)/1000
  self.timing=dict(e2e_seconds=elapsed,stages=times,profile=profile)
  return dict(answer=answer,rounds=int(c[0]),dependency_batches=int(c[1]),hbf_pages=reads,hbf_bytes=4096*reads,exact_evaluations=int(c[2]),pq_evaluations=int(c[3]),pq_batches=int(c[4]),pruned_nodes=int(c[5]),truncated=bool(c[7]>=0),trace=history)
