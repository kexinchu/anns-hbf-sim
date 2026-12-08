import cupy as cp
import numpy as np
hist=cp.RawKernel(r'''
extern "C" __global__ void hist(const float*x,int n,unsigned int*state,int shift,unsigned int*h){
 __shared__ unsigned int b[256];int t=threadIdx.x;b[t]=0;__syncthreads();unsigned int prefix=state[0];
 for(int i=blockIdx.x*blockDim.x+t;i<n;i+=gridDim.x*blockDim.x){unsigned int u=__float_as_uint(x[i]);if(shift==24 || (u>>(shift+8))==(prefix>>(shift+8)))atomicAdd(b+((u>>shift)&255),1);}
 __syncthreads();atomicAdd(h+t,b[t]);}
''','hist')
choose=cp.RawKernel(r'''
extern "C" __global__ void choose(unsigned int*h,unsigned int*s,int shift){if(threadIdx.x==0){unsigned int r=s[1],a=0;for(int b=0;b<256;b++){if(a+h[b]>=r){s[0]|=((unsigned)b<<shift);s[1]=r-a;break;}a+=h[b];}}}
''','choose')
flags=cp.RawKernel(r'''
extern "C" __global__ void flags(const float*x,int n,const unsigned int*s,int*a,int*b){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){unsigned int u=__float_as_uint(x[i]);a[i]=u<s[0];b[i]=u==s[0];}}
''','flags')
scatter=cp.RawKernel(r'''
extern "C" __global__ void scatter(const float*x,int n,const unsigned int*s,const int*a,const int*b,int k,int*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){unsigned int u=__float_as_uint(x[i]);if(u<s[0])out[a[i]-1]=i;else if(u==s[0] && b[i]<=k-a[n-1])out[a[n-1]+b[i]-1]=i;}}
''','scatter')
def select(x,k):
 n=len(x);s=cp.zeros(2,dtype=cp.uint32);s[1:2].fill(k)
 for shift in (24,16,8,0):
  h=cp.zeros(256,dtype=cp.uint32);hist((256,),(256,),(x,np.int32(n),s,np.int32(shift),h));choose((1,),(1,),(h,s,np.int32(shift)))
 a=cp.empty(n,dtype=cp.int32);b=cp.empty(n,dtype=cp.int32);flags(((n+255)//256,),(256,),(x,np.int32(n),s,a,b));a=cp.cumsum(a,dtype=cp.int32);b=cp.cumsum(b,dtype=cp.int32);out=cp.empty(k,dtype=cp.int32);scatter(((n+255)//256,),(256,),(x,np.int32(n),s,a,b,np.int32(k),out));return out
