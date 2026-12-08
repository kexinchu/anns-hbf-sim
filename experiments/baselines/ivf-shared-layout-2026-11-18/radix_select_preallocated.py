import cupy as cp,numpy as np
from radix_select import hist,choose,flags,scatter
class RadixWorkspace:
 def __init__(self,n,k):
  self.n=n;self.k=k;self.state=cp.empty(2,dtype='u4');self.h=cp.empty(256,dtype='u4');self.a=cp.empty(n,dtype='i4');self.b=cp.empty(n,dtype='i4');self.pa=cp.empty(n,dtype='i4');self.pb=cp.empty(n,dtype='i4');self.out=cp.empty(k,dtype='i4')
 def __call__(self,x):
  n=self.n;k=self.k;s=self.state;s[:1].fill(0);s[1:].fill(k)
  for shift in (24,16,8,0):
   self.h.fill(0);hist((256,),(256,),(x,np.int32(n),s,np.int32(shift),self.h));choose((1,),(1,),(self.h,s,np.int32(shift)))
  flags(((n+255)//256,),(256,),(x,np.int32(n),s,self.a,self.b));cp.cumsum(self.a,dtype=cp.int32,out=self.pa);cp.cumsum(self.b,dtype=cp.int32,out=self.pb);scatter(((n+255)//256,),(256,),(x,np.int32(n),s,self.pa,self.pb,np.int32(k),self.out));return self.out
