"""Standard streaming exact top-k, persistent storage independent of corpus N.
Finite nonnegative float32 real scores; +infinity used only for padding.
Maintains winners in increasing global input index, preserving exact ties.
"""
import cupy as cp
import numpy as np
from bounded_select import BoundedWorkspace,count,prefix
from radix_select import hist,choose
stable=cp.RawKernel(r'''
extern "C" __global__ void stable(const float*x,int n,const unsigned*s,const int*a,const int*b,int k,int*out){
 __shared__ int aa[256],bb[256];int t=threadIdx.x,i=blockIdx.x*256+t;unsigned u=i<n?__float_as_uint(x[i]):0;
 int less=i<n&&u<s[0],equal=i<n&&u==s[0];aa[t]=less;bb[t]=equal;__syncthreads();
 for(int stride=1;stride<256;stride*=2){int va=t>=stride?aa[t-stride]:0,vb=t>=stride?bb[t-stride]:0;__syncthreads();aa[t]+=va;bb[t]+=vb;__syncthreads();}
 int eq=b[blockIdx.x]+bb[t],need=k-s[2];if(less||(equal&&eq<=need))out[a[blockIdx.x]+aa[t]+min(eq,need)-1]=i;
}''','stable')
copyids=cp.RawKernel(r'''
extern "C" __global__ void copyids(const int*src,int*dst,int k){int j=blockIdx.x*256+threadIdx.x;if(j<k)dst[j]=src[j];}
''','copyids')
class TiledWorkspace:
 def __init__(self,tile,k):
  if tile<k:raise ValueError('tile must be >= k')
  self.tile=tile;self.k=k;self.n=tile+k;self.radix=BoundedWorkspace(self.n,k)
  self.candidates=cp.empty(self.n,'f4');self.winners=cp.empty(k,'f4');self.ids=cp.empty(k,'i4');self.nextids=cp.empty(k,'i4');self.offset=cp.empty(1,'i4')
  self.reset()
 @property
 def bytes(self):return self.radix.bytes+sum(a.nbytes for a in (self.candidates,self.winners,self.ids,self.nextids,self.offset))
 def reset(self):self.winners.fill(cp.inf);self.ids.fill(-1)
 def run_step(self):
  w=self.radix;x=self.candidates;x[:self.k]=self.winners
  w.state.fill(0);w.state[1:2].fill(self.k)
  for shift in (24,16,8,0):
   w.h.fill(0);hist((256,),(256,),(x,np.int32(self.n),w.state,np.int32(shift),w.h));choose((1,),(1,),(w.h,w.state,np.int32(shift)))
  count((w.nb,),(256,),(x,np.int32(self.n),w.state,w.a,w.b));prefix((1,),(256,),(w.a,w.b,np.int32(w.nb),w.state));stable((w.nb,),(256,),(x,np.int32(self.n),w.state,w.a,w.b,np.int32(self.k),w.out))
  gather_device_offset(((self.k+255)//256,),(256,),(x,w.out,self.ids,self.winners,self.nextids,np.int32(self.k),self.offset));copyids(((self.k+255)//256,),(256,),(self.nextids,self.ids,np.int32(self.k)))
gather_device_offset=cp.RawKernel(r'''
extern "C" __global__ void gather_device_offset(const float*x,const int*selected,const int*oldids,float*w,int*newids,int k,const int*offset){int j=blockIdx.x*256+threadIdx.x;if(j<k){int i=selected[j];w[j]=x[i];newids[j]=i<k?oldids[i]:offset[0]+i-k;}}
''','gather_device_offset')
