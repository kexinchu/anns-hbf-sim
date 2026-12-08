"""Measured-compatible selector candidates, ordinary public/library primitives.
All outputs match total key (nonnegative finite score, original input position).
One candidate is alive at a time. No global-strongest claim.
"""
from pathlib import Path
import ctypes as ct
import cupy as cp
import numpy as np
from bounded_select import BoundedWorkspace
from selector_standard_primitives import StandardWorkspace

class StrongSelector:
 def __init__(self,max_n,max_r,stream,method='standard',budget_bytes=1024**3,feature_only=False):
  assert method in ('old','standard','air0','air1','air2','air3')
  self.method=method;self.max_n=max_n;self.max_r=max_r;self.stream=stream
  free,_=cp.cuda.runtime.memGetInfo()
  self.budget=min(int(budget_bytes),1024**3,int(free)-8*1024**2)
  assert self.budget>0
  assert not feature_only or method.startswith('air')
  self.w=None if feature_only else BoundedWorkspace(max_n,max_r) if method=='old' else StandardWorkspace(max_n,max_r)
  self.values=None;self.indices=None;self.native_out=None;self.resource=None
  if method.startswith('air'):
   import rmm
   self.rmm=rmm;self.original_mr=rmm.mr.get_current_device_resource()
   self.limited=rmm.mr.LimitingResourceAdaptor(self.original_mr,512*1024**2)
   self.stats=rmm.mr.StatisticsResourceAdaptor(self.limited)
   rmm.mr.set_current_device_resource(self.stats)
   P=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages')
   for rel in ('nvidia/cuda_nvrtc/lib/libnvrtc.so.12','rapids_logger/lib64/librapids_logger.so',
               'librmm/lib64/librmm.so','libcuvs/lib64/libcuvs.so'):
    ct.CDLL(str(P/rel),mode=ct.RTLD_GLOBAL)
   self.api=ct.CDLL(str(Path(__file__).parent/'selector_air_bridge_v2.so'))
   self.api.selector_air_create.argtypes=[ct.c_void_p];self.api.selector_air_create.restype=ct.c_void_p
   self.api.selector_air_destroy.argtypes=[ct.c_void_p];self.api.selector_air_destroy.restype=ct.c_int
   self.api.selector_air_error.restype=ct.c_char_p
   self.api.selector_air_run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int]
   self.api.selector_air_run.restype=ct.c_int
   self.resource=self.api.selector_air_create(stream.ptr)
   assert self.resource,self.api.selector_air_error()
   self.values=cp.empty(max_r,'f4');self.indices=cp.empty(max_r,'i8')
   self.native_out=cp.empty(max_r,'i4')
  assert self.bytes+(512*1024**2 if self.resource else 0)<=self.budget,'common selector budget exceeded'
 @property
 def bytes(self):return (0 if self.w is None else self.w.bytes)+(0 if self.values is None else self.values.nbytes+self.indices.nbytes+self.native_out.nbytes)
 def select(self,scores,r):
  n=scores.size;assert 0<r<=self.max_r and r<=n<=self.max_n
  assert self.w is not None,'feature-only handle cannot select candidate IDs'
  if self.method=='old':
   self.w.n=n;self.w.nb=(n+255)//256;self.w.k=r
   self.w(scores)
  else:
   self.w.configure(n,r)
   if self.method=='standard':self.w(scores)
   else:
    code=self.api.selector_air_run(self.resource,scores.data.ptr,n,self.values.data.ptr,
                                  self.indices.data.ptr,r,int(self.method[-1]))
    assert code==0,self.api.selector_air_error()
    self.w.repair(scores,self.values[:r])
  return self.w.out[:r]
 def native_select(self,scores,r):
  """Legitimate arbitrary-boundary-tie policy; GPU int64-to-int32 conversion paid."""
  assert self.resource is not None and 0<r<=self.max_r and r<=scores.size<=self.max_n<2**31
  code=self.api.selector_air_run(self.resource,scores.data.ptr,scores.size,
    self.values.data.ptr,self.indices.data.ptr,r,int(self.method[-1]))
  assert code==0,self.api.selector_air_error()
  cp.copyto(self.native_out[:r],self.indices[:r],casting='unsafe')
  return self.native_out[:r]
 def nearest10_values(self,scores,algorithm=None):
  """AIR value-only control: exact order statistics, arbitrary tied IDs harmless.
  Reuses this handle/output; consumed before a subsequent select overwrites it.
  For non-AIR main selection, allocate one separate AIR helper and charge its
  payload plus RMM peak together with the main selector, not two free budgets.
  """
  assert self.resource is not None and self.max_r>=10
  assert 10<=scores.size<=self.max_n
  algo=int(self.method[-1]) if algorithm is None else int(algorithm)
  assert 0<=algo<=3
  code=self.api.selector_air_run(self.resource,scores.data.ptr,scores.size,
    self.values.data.ptr,self.indices.data.ptr,10,algo)
  assert code==0,self.api.selector_air_error()
  return self.values[:10]
 def ledger(self):
  result=dict(method=self.method,payload_bytes=self.bytes,common_max_bytes=self.budget,
   native_int32_conversion_output_bytes=0 if self.native_out is None else self.native_out.nbytes)
  if self.resource:
   c=self.stats.allocation_counts
   result.update(rmm_peak_bytes=int(c.peak_bytes),rmm_current_bytes=int(c.current_bytes),rmm_cap_bytes=512*1024**2)
   assert result['rmm_peak_bytes']<=512*1024**2
  return result
 def close(self):
  self.stream.synchronize()
  if self.resource:
   assert self.api.selector_air_destroy(self.resource)==0
   self.resource=None
   self.rmm.mr.set_current_device_resource(self.original_mr)
