"""Standard warp-aggregated histogram/hierarchical scan; exact score/index top-k.
Nonnegative finite float32. Remote GPU execution only. No novel algorithm claim.
"""
import cupy as cp
import numpy as np
from radix_select import choose
HIST=cp.RawKernel(r'''
extern "C" __global__ void hist_fast(const float*x,int n,unsigned*s,int shift,unsigned*h){
 __shared__ unsigned b[256];int t=threadIdx.x;b[t]=0;__syncthreads();unsigned pre=s[0];
 for(int i=blockIdx.x*256+t;i<n;i+=gridDim.x*256){
  unsigned u=__float_as_uint(x[i]);bool good=shift==24 || (u>>(shift+8))==(pre>>(shift+8));
  unsigned mask=__ballot_sync(__activemask(),good);
  if(good){unsigned v=(u>>shift)&255,group=__match_any_sync(mask,v);
   if((t&31)==__ffs(group)-1)atomicAdd(b+v,__popc(group));}
 }
 __syncthreads();atomicAdd(h+t,b[t]);
}''','hist_fast')
COUNT=cp.RawKernel(r'''
extern "C" __global__ void count_fast(const float*x,int n,const unsigned*s,int*a,int*b){
 __shared__ int wa[8],wb[8];int t=threadIdx.x,i=blockIdx.x*256+t;
 unsigned u=i<n?__float_as_uint(x[i]):0;
 unsigned la=__ballot_sync(0xffffffff,i<n&&u<s[0]),lb=__ballot_sync(0xffffffff,i<n&&u==s[0]);
 if((t&31)==0){wa[t>>5]=__popc(la);wb[t>>5]=__popc(lb);}__syncthreads();
 if(t==0){int sa=0,sb=0;for(int j=0;j<8;j++){sa+=wa[j];sb+=wb[j];}a[blockIdx.x]=sa;b[blockIdx.x]=sb;}
}''','count_fast')
SCAN=cp.RawKernel(r'''
extern "C" __global__ void scan_pair(int*a,int*b,int n,int*sa,int*sb){
 __shared__ int wa[8],wb[8];int t=threadIdx.x,i=blockIdx.x*256+t,lane=t&31,w=t>>5;
 int va=i<n?a[i]:0,vb=i<n?b[i]:0,xa=va,xb=vb;
 for(int step=1;step<32;step*=2){int aa=__shfl_up_sync(0xffffffff,xa,step),bb=__shfl_up_sync(0xffffffff,xb,step);if(lane>=step){xa+=aa;xb+=bb;}}
 if(lane==31){wa[w]=xa;wb[w]=xb;}__syncthreads();
 if(w==0){int ua=lane<8?wa[lane]:0,ub=lane<8?wb[lane]:0;
  for(int step=1;step<8;step*=2){int aa=__shfl_up_sync(0xffffffff,ua,step),bb=__shfl_up_sync(0xffffffff,ub,step);if(lane>=step){ua+=aa;ub+=bb;}}
  if(lane<8){wa[lane]=ua;wb[lane]=ub;}}
 __syncthreads();if(i<n){a[i]=xa-va+(w?wa[w-1]:0);b[i]=xb-vb+(w?wb[w-1]:0);}
 if(t==0){sa[blockIdx.x]=wa[7];sb[blockIdx.x]=wb[7];}
}''','scan_pair')
ADD=cp.RawKernel(r'''
extern "C" __global__ void add_pair(int*a,int*b,int n,const int*sa,const int*sb){int i=blockIdx.x*256+threadIdx.x;if(i<n){a[i]+=sa[i/256];b[i]+=sb[i/256];}}
''','add_pair')
TOTAL=cp.RawKernel(r'''
extern "C" __global__ void set_total(unsigned*s,const int*a){s[2]=a[0];}
''','set_total')
COMPACT=cp.RawKernel(r'''
extern "C" __global__ void compact_fast(const float*x,int n,const unsigned*s,const int*a,const int*b,int k,int*out){
 __shared__ int wa[8],wb[8];int t=threadIdx.x,i=blockIdx.x*256+t,w=t>>5,lane=t&31;
 unsigned u=i<n?__float_as_uint(x[i]):0;bool less=i<n&&u<s[0],equal=i<n&&u==s[0];
 unsigned ma=__ballot_sync(0xffffffff,less),mb=__ballot_sync(0xffffffff,equal);
 if(lane==0){wa[w]=__popc(ma);wb[w]=__popc(mb);}__syncthreads();
 int offa=0,offb=0;for(int j=0;j<w;j++){offa+=wa[j];offb+=wb[j];}
 unsigned lower=lane==0?0:((1u<<lane)-1u);
 if(less)out[a[blockIdx.x]+offa+__popc(ma&lower)]=i;
 if(equal){int p=b[blockIdx.x]+offb+__popc(mb&lower);if(p<k-s[2])out[s[2]+p]=i;}
}''','compact_fast')
THRESHOLD=cp.RawKernel(r'''
extern "C" __global__ void threshold(const float*v,int k,unsigned*s){
 __shared__ float a[8];int t=threadIdx.x;float x=0;
 for(int i=t;i<k;i+=256)x=fmaxf(x,v[i]);
 for(int step=16;step;step/=2)x=fmaxf(x,__shfl_down_sync(0xffffffff,x,step));
 if((t&31)==0)a[t>>5]=x;__syncthreads();
 if(t<32){x=t<8?a[t]:0;for(int step=16;step;step/=2)x=fmaxf(x,__shfl_down_sync(0xffffffff,x,step));if(t==0){s[0]=__float_as_uint(x);s[1]=k;}}
}''','threshold')
class StandardWorkspace:
 def __init__(self,nmax,kmax):
  assert 0<kmax<=nmax<2**31
  self.nmax=nmax;self.kmax=kmax;self.n=nmax;self.k=kmax
  self.state=cp.empty(3,'u4');self.h=cp.empty(256,'u4');self.out=cp.empty(kmax,'i4')
  self.levels=[];n=(nmax+255)//256
  while True:
   self.levels.append((cp.empty(n,'i4'),cp.empty(n,'i4')))
   if n==1:break
   n=(n+255)//256
  self.total_a=cp.empty(1,'i4');self.total_b=cp.empty(1,'i4')
 @property
 def bytes(self):return sum(x.nbytes for x in (self.state,self.h,self.out,self.total_a,self.total_b))+sum(a.nbytes+b.nbytes for a,b in self.levels)
 def configure(self,n,k):
  assert 0<k<=self.kmax and k<=n<=self.nmax;self.n=n;self.k=k
 def finish(self,x):
  n=self.n;nb=(n+255)//256;a,b=self.levels[0]
  COUNT((nb,),(256,),(x,np.int32(n),self.state,a,b))
  sizes=[];level=0;count=nb
  while True:
   a,b=self.levels[level];blocks=(count+255)//256
   ta,tb=(self.total_a,self.total_b) if blocks==1 else self.levels[level+1]
   SCAN((blocks,),(256,),(a,b,np.int32(count),ta,tb));sizes.append(count)
   if blocks==1:break
   level+=1;count=blocks
  TOTAL((1,),(1,),(self.state,self.total_a))
  for j in range(level-1,-1,-1):
   a,b=self.levels[j];sa,sb=self.levels[j+1];count=sizes[j]
   ADD(((count+255)//256,),(256,),(a,b,np.int32(count),sa,sb))
  a,b=self.levels[0]
  COMPACT((nb,),(256,),(x,np.int32(n),self.state,a,b,np.int32(self.k),self.out))
  return self.out[:self.k]
 def __call__(self,x):
  assert x.dtype==cp.float32 and x.size==self.n
  self.state.fill(0);self.state[1:2].fill(self.k)
  for shift in (24,16,8,0):
   self.h.fill(0);HIST((256,),(256,),(x,np.int32(self.n),self.state,np.int32(shift),self.h))
   choose((1,),(1,),(self.h,self.state,np.int32(shift)))
  return self.finish(x)
 def repair(self,x,selected_values):
  THRESHOLD((1,),(256,),(selected_values,np.int32(self.k),self.state))
  return self.finish(x)
def precompile():
 for kernel in (HIST,COUNT,SCAN,ADD,TOTAL,COMPACT,THRESHOLD):kernel.compile()
