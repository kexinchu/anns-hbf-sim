"""Exact top-k set for finite nonnegative float32, ties by lower input index.
Output order: all strictly lower scores in input order, then selected threshold ties.
Owned, graph-safe workspace: 8*ceil(N/256)+4*k+1036 bytes (excluding scores).
"""
import cupy as cp
import numpy as np
from radix_select import hist, choose
count = cp.RawKernel(r'''
extern "C" __global__ void count(const float*x,int n,const unsigned*s,int*a,int*b){
 __shared__ int aa[256],bb[256];int t=threadIdx.x,i=blockIdx.x*256+t;
 unsigned u=i<n?__float_as_uint(x[i]):0;aa[t]=i<n&&u<s[0];bb[t]=i<n&&u==s[0];__syncthreads();
 for(int stride=128;stride;stride/=2){if(t<stride){aa[t]+=aa[t+stride];bb[t]+=bb[t+stride];}__syncthreads();}
 if(!t){a[blockIdx.x]=aa[0];b[blockIdx.x]=bb[0];}
}''','count')
prefix = cp.RawKernel(r'''
extern "C" __global__ void prefix(int*a,int*b,int n,unsigned*s){
 __shared__ int aa[256],bb[256];int t=threadIdx.x,chunk=(n+255)/256,lo=t*chunk,hi=min(n,lo+chunk),sa=0,sb=0;
 for(int i=lo;i<hi;i++){int va=a[i],vb=b[i];a[i]=sa;b[i]=sb;sa+=va;sb+=vb;}aa[t]=sa;bb[t]=sb;__syncthreads();
 for(int stride=1;stride<256;stride*=2){int va=t>=stride?aa[t-stride]:0,vb=t>=stride?bb[t-stride]:0;__syncthreads();aa[t]+=va;bb[t]+=vb;__syncthreads();}
 int offa=t?aa[t-1]:0,offb=t?bb[t-1]:0;for(int i=lo;i<hi;i++){a[i]+=offa;b[i]+=offb;}if(!t)s[2]=aa[255];
}''','prefix')
compact = cp.RawKernel(r'''
extern "C" __global__ void compact(const float*x,int n,const unsigned*s,const int*a,const int*b,int k,int*out){
 __shared__ int aa[256],bb[256];int t=threadIdx.x,i=blockIdx.x*256+t;unsigned u=i<n?__float_as_uint(x[i]):0;
 int less=i<n&&u<s[0],equal=i<n&&u==s[0];aa[t]=less;bb[t]=equal;__syncthreads();
 for(int stride=1;stride<256;stride*=2){int va=t>=stride?aa[t-stride]:0,vb=t>=stride?bb[t-stride]:0;__syncthreads();aa[t]+=va;bb[t]+=vb;__syncthreads();}
 if(less)out[a[blockIdx.x]+aa[t]-1]=i;
 if(equal){int pos=b[blockIdx.x]+bb[t]-1;if(pos<k-s[2])out[s[2]+pos]=i;}
}''','compact')
class BoundedWorkspace:
 def __init__(self,n,k):
  if not 0<k<=n or n>=2**31:raise ValueError('require 0<k<=n<2**31')
  self.n=n;self.k=k;self.nb=(n+255)//256
  self.state=cp.empty(3,'u4');self.h=cp.empty(256,'u4');self.a=cp.empty(self.nb,'i4');self.b=cp.empty(self.nb,'i4');self.out=cp.empty(k,'i4')
 @property
 def bytes(self):return sum(x.nbytes for x in (self.state,self.h,self.a,self.b,self.out))
 def __call__(self,x):
  if x.dtype!=cp.float32 or x.size!=self.n or not x.flags.c_contiguous:raise ValueError('contiguous float32 scores required')
  self.state.fill(0);self.state[1:2].fill(self.k)
  for shift in (24,16,8,0):
   self.h.fill(0);hist((256,),(256,),(x,np.int32(self.n),self.state,np.int32(shift),self.h));choose((1,),(1,),(self.h,self.state,np.int32(shift)))
  count((self.nb,),(256,),(x,np.int32(self.n),self.state,self.a,self.b))
  prefix((1,),(256,),(self.a,self.b,np.int32(self.nb),self.state))
  compact((self.nb,),(256,),(x,np.int32(self.n),self.state,self.a,self.b,np.int32(self.k),self.out))
  return self.out
