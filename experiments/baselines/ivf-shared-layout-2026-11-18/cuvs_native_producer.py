"""Resident cuVS producer with arbitrary ADC boundary ties; separate quality policy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import socket,ctypes as ct,json,time,hashlib,gc,argparse
from pathlib import Path
assert socket.gethostname()=='kexin-server'
import numpy as np,cupy as cp
from adaptive_native_producer import FULL,TILE
P=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages');ROOT=Path(__file__).resolve().parent
for lib in [P/'nvidia/cuda_nvrtc/lib/libnvrtc.so.12',P/'rapids_logger/lib64/librapids_logger.so',P/'librmm/lib64/librmm.so',P/'libcuvs/lib64/libcuvs.so']:
 ct.CDLL(str(lib),mode=ct.RTLD_GLOBAL)
LIB=P/'libcuvs/lib64/libcuvs_c.so';api=ct.CDLL(str(LIB));api.cuvsGetLastErrorText.restype=ct.c_char_p
import rmm
class Device(ct.Structure):_fields_=[('type',ct.c_int),('id',ct.c_int)]
class DType(ct.Structure):_fields_=[('code',ct.c_uint8),('bits',ct.c_uint8),('lanes',ct.c_uint16)]
class Tensor(ct.Structure):_fields_=[('data',ct.c_void_p),('device',Device),('ndim',ct.c_int),('dtype',DType),('shape',ct.POINTER(ct.c_int64)),('strides',ct.POINTER(ct.c_int64)),('byte_offset',ct.c_uint64)]
class Managed(ct.Structure):_fields_=[('dl_tensor',Tensor),('manager_ctx',ct.c_void_p),('deleter',ct.c_void_p)]
for name,args in [('cuvsResourcesCreate',[ct.POINTER(ct.c_size_t)]),('cuvsResourcesDestroy',[ct.c_size_t]),('cuvsResourcesSetWorkspacePool',[ct.c_size_t,ct.c_size_t]),('cuvsStreamSet',[ct.c_size_t,ct.c_void_p]),('cuvsSelectK',[ct.c_size_t,ct.POINTER(Managed),ct.POINTER(Managed),ct.POINTER(Managed)])]:
 getattr(api,name).argtypes=args;getattr(api,name).restype=ct.c_int
def check(code):
 if code!=1:raise RuntimeError(api.cuvsGetLastErrorText())
def dl(a):
 shape=(ct.c_int64*2)(1,a.size);t=Managed(Tensor(a.data.ptr,Device(2,cp.cuda.Device().id),2,DType(2 if a.dtype==cp.float32 else 0,a.dtype.itemsize*8,1),shape,None,0),None,None);t.owner=a;t.shape_owner=shape;return t

# No graph capture. cuVS threshold ties are intentionally unspecified; raw reranking
# must use (integer distance, original ID) and qualify this policy separately.
GATHER=cp.RawKernel(r'''
extern "C" __global__ void gather(const long long*selected,const int*old,int*out,int k,int offset){int j=blockIdx.x*256+threadIdx.x;if(j>=k)return;long long x=selected[j];out[j]=x<k?old[x]:offset+(int)x-k;}
''','gather')

class Select:
 def __init__(self,x,k,stream):
  self.x=x;self.k=k;self.stream=stream;self.values=cp.empty(k,'f4');self.indices=cp.empty(k,'i8')
  self.resource=ct.c_size_t();check(api.cuvsResourcesCreate(ct.byref(self.resource)))
  check(api.cuvsStreamSet(self.resource,stream.ptr));check(api.cuvsResourcesSetWorkspacePool(self.resource,0))
  self.owner=[dl(x),dl(self.values),dl(self.indices)]
 def run(self,n=None):
  self.owner[0].shape_owner[1]=self.x.size if n is None else n
  check(api.cuvsSelectK(self.resource,*(ct.byref(t) for t in self.owner)))
 def close(self):
  self.stream.synchronize();check(api.cuvsResourcesDestroy(self.resource))

def workspace_bytes(n,k,tile=None):
 # Full: scores + float32 output + int64 indices.
 # Tiled: candidates[k+tile], outputs, two int32 ID buffers, scalar ADC offset.
 return 4*n+12*k if tile is None else 4*tile+24*k+4

class CuvsPlan:
 def __init__(self,p,k,tile=None):
  # Explicit fence for default-stream corpus/book uploads before nonblocking use.
  cp.cuda.Device().synchronize()
  self.p=p;self.k=min(k,p.n);self.n=p.n;self.tile=tile
  if tile is None:self.scores=cp.empty(self.n,'f4')
  else:
   assert tile>=self.k
   self.scores=cp.empty(self.k+tile,'f4');self.ids=cp.empty(self.k,'i4');self.next_ids=cp.empty(self.k,'i4');self.offset=cp.empty(1,'i4')
  self.selector=Select(self.scores,self.k,p.stream)
 def run(self,reference=None):
  # Validation copies/synchronization are deliberately excluded from timing runs.
  p=self.p;k=self.k
  with p.stream:
   p.setup()
   if self.tile is None:
    FULL((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,self.scores,np.int32(p.bits),np.int32(p.ks)))
    self.selector.run()
   else:
    self.scores[:k].fill(cp.inf);self.ids.fill(-1)
    for off in range(0,self.n,self.tile):
     count=min(self.tile,self.n-off);self.offset.fill(off)
     TILE(((count+255)//256,),(256,),(p.dev[0],p.dev[1],p.meta,p.ends,p.table,self.scores[k:],self.offset,np.int32(self.n),np.int32(count),np.int32(p.bits),np.int32(p.ks)))
     self.selector.run(k+count)
     GATHER(((k+255)//256,),(256,),(self.selector.indices,self.ids,self.next_ids,np.int32(k),np.int32(off)))
     cp.copyto(self.ids,self.next_ids);cp.copyto(self.scores[:k],self.selector.values)
     if reference is not None:
      chunk=cp.asnumpy(self.scores[k:k+count],stream=p.stream)
      assert np.array_equal(chunk.view('u4'),reference[off:off+count].view('u4'))
      self.check(reference[:off+count])
  if reference is not None:
   if self.tile is None:assert np.array_equal(cp.asnumpy(self.scores,stream=p.stream).view('u4'),reference.view('u4'))
   return self.check(reference)
 def check(self,reference):
  indices=cp.asnumpy(self.selector.indices if self.tile is None else self.ids,stream=self.p.stream).astype('i8')
  assert len(np.unique(indices))==self.k and np.all((indices>=0)&(indices<len(reference)))
  values=cp.asnumpy(self.selector.values,stream=self.p.stream)
  assert np.array_equal(values.view('u4'),reference[indices].view('u4'))
  threshold=np.partition(reference,self.k-1)[self.k-1]
  assert np.all(values<=threshold)
  below=np.flatnonzero(reference<threshold)
  assert len(np.intersect1d(indices,below))==len(below)
  return np.sort(indices).astype('i4')
 def close(self):self.selector.close()
