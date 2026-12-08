"""Single-flight ordinary producer with persistent bounded scratch. Remote only."""
import time
import numpy as np
import cupy as cp
from adaptive_native_producer import FULL,TILE,tile_bytes
from tiled_select import TiledWorkspace

class OrdinaryServing:
 def __init__(self,p,k,method,rmm_limit=0):
  assert method in ('custom','cuvs')
  self.p=p;self.k=k;self.method=method;self.rmm_limit=rmm_limit
  self.available=p.available();budget=self.available-rmm_limit
  formula=(lambda t:tile_bytes(t,k)) if method=='custom' else (lambda t:4*t+24*k+4)
  lo=k;hi=p.max_n
  assert formula(lo)<=budget,'minimum reusable workspace does not fit'
  while lo<hi:
   mid=(lo+hi+1)//2
   if formula(mid)<=budget:lo=mid
   else:hi=mid-1
  self.capacity=(lo//256)*256
  assert self.capacity>=k
  self.full_capacity=self.capacity+k;self.tile=1<<(self.capacity.bit_length()-1)
  self.workspace_bytes=formula(self.capacity);self.views={};self.input_capacity=self.capacity+k
  if method=='custom':
   self.w=TiledWorkspace(self.capacity,k)
  else:
   import rmm
   from cuvs_native_producer import CuvsPlan
   self.rmm=rmm;self.original_mr=rmm.mr.get_current_device_resource()
   self.limited=rmm.mr.LimitingResourceAdaptor(self.original_mr,rmm_limit)
   self.stats=rmm.mr.StatisticsResourceAdaptor(self.limited)
   rmm.mr.set_current_device_resource(self.stats)
   p.n=p.max_n
   self.w=CuvsPlan(p,k,self.capacity)
  cp.cuda.Device().synchronize();p.snap('ordinary_persistent_arena')
 def run(self,cells,q):
  # Common timed endpoint starts with an already-routed CPU query, before packing.
  p=self.p;p.prepare(cells,q);n=p.n;k=self.k
  assert n>=k,'finite validation runner does not implement variable capped R'
  self.last_kind='full' if n<=self.full_capacity else 'tiled'
  with p.stream:
   p.setup()
   if self.last_kind=='full':
    scores=self.w.candidates[:n] if self.method=='custom' else self.w.scores[:n]
    FULL((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,scores,np.int32(p.bits),np.int32(p.ks)))
    if self.method=='custom':
     radix=self.w.radix;radix.n=n;radix.nb=(n+255)//256;radix(scores);self.output=radix.out
    else:
     self.w.selector.run(n);self.output=self.w.selector.indices
   else:
    if self.method=='custom':self.w.reset()
    else:self.w.scores[:k].fill(cp.inf);self.w.ids.fill(-1)
    for off in range(0,n,self.tile):
     count=min(self.tile,n-off);self.w.offset.fill(off)
     scores=self.w.candidates if self.method=='custom' else self.w.scores
     TILE(((count+255)//256,),(256,),(p.dev[0],p.dev[1],p.meta,p.ends,p.table,scores[k:],self.w.offset,np.int32(n),np.int32(count),np.int32(p.bits),np.int32(p.ks)))
     if self.method=='custom':
      self.w.n=k+count;self.w.radix.n=k+count;self.w.radix.nb=(k+count+255)//256;self.w.run_step()
     else:
      from cuvs_native_producer import GATHER
      self.w.selector.run(k+count)
      GATHER(((k+255)//256,),(256,),(self.w.selector.indices,self.w.ids,self.w.next_ids,np.int32(k),np.int32(off)))
      cp.copyto(self.w.ids,self.w.next_ids);cp.copyto(self.w.scores[:k],self.w.selector.values)
    self.output=self.w.ids
  return self.output
 def measure(self,cells,q,begin,end):
  wall=time.perf_counter()
  begin.record(self.p.stream)
  self.run(cells,q)
  end.record(self.p.stream);end.synchronize()
  return dict(wall_ms=(time.perf_counter()-wall)*1000,cuda_interval_ms=float(cp.cuda.get_elapsed_time(begin,end)),kind=self.last_kind,n=self.p.n)
 def positions(self):
  # Diagnostic only, outside candidate-ready timing. No production CPU hop implied.
  return np.sort(cp.asnumpy(self.output,stream=self.p.stream).astype('i4'))
 def memory(self):
  result=dict(capacity=self.capacity,full_capacity=self.full_capacity,tile=self.tile,workspace_bytes=self.workspace_bytes,driver_reserve_bytes=self.p.reserve,rmm_limit_bytes=self.rmm_limit,raw_staging_bytes=144*self.k)
  if self.method=='cuvs':
   c=self.stats.allocation_counts;result.update(rmm_peak_bytes=int(c.peak_bytes),rmm_current_bytes=int(c.current_bytes));assert c.peak_bytes<=self.rmm_limit
  return result
 def close(self):
  self.p.stream.synchronize()
  if self.method=='cuvs':
   self.w.close();self.rmm.mr.set_current_device_resource(self.original_mr)
